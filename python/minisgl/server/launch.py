from __future__ import annotations

import logging
import multiprocessing as mp
import os
import sys
import threading
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, List

from minisgl.distributed import DistributedInfo
from minisgl.utils import init_logger

if TYPE_CHECKING:
    from .args import ServerArgs


def _run_scheduler(args: ServerArgs, ack_queue: mp.Queue[str]) -> None:
    import torch
    from minisgl.scheduler import Scheduler

    with torch.inference_mode():
        scheduler = Scheduler(args)
        scheduler.sync_all_ranks()

        if args.tp_info.is_primary():
            ack_queue.put("Scheduler is ready")

        if args.silent_output:
            logging.disable(logging.INFO)

        try:
            scheduler.run_forever()
        except KeyboardInterrupt:
            logger = init_logger(__name__)
            if args.tp_info.is_primary():
                print()  # for a clean newline after ^C
                logger.info("Scheduler exiting gracefully...")
            scheduler.shutdown()


def _exit_when_a_worker_fails(procs: List[mp.Process], shutting_down: Callable[[], bool]) -> None:
    """
    Stop the whole server once any worker process exits with an error.

    Without this, a crashed scheduler leaves the API server up: it accepts new requests,
    but they never complete, and a crash during startup blocks the ready wait forever.
    """
    from multiprocessing.connection import wait

    logger = init_logger(__name__, "initializer")
    alive = {p.sentinel: p for p in procs}
    while alive:
        for sentinel in wait(list(alive)):
            proc = alive.pop(sentinel)
            proc.join()  # reap it, or exitcode can still read None
            if proc.exitcode != 0 and not shutting_down():
                logger.error(f"{proc.name} exited with code {proc.exitcode}, shutting down")
                for p in procs:
                    if p.is_alive():
                        p.kill()
                os._exit(1)


def launch_server(run_shell: bool = False) -> None:
    from .api_server import get_global_state, run_api_server
    from .args import parse_args

    server_args, run_shell = parse_args(sys.argv[1:], run_shell)
    logger = init_logger(__name__, "initializer")

    def start_subprocess() -> None:
        import multiprocessing as mp

        from minisgl.tokenizer import tokenize_worker

        mp.set_start_method("spawn", force=True)

        world_size = server_args.tp_info.size
        # a multiprocessing queue to receive ack from subprocesses
        # so that we can guarantee all subprocesses are ready
        ack_queue: mp.Queue[str] = mp.Queue()
        procs: List[mp.Process] = []

        def start(**kwargs) -> None:
            procs.append(mp.Process(**kwargs))
            procs[-1].start()

        for i in range(world_size):
            new_args = replace(
                server_args,
                tp_info=DistributedInfo(i, world_size),
            )
            start(
                target=_run_scheduler,
                args=(new_args, ack_queue),
                daemon=False,
                name=f"minisgl-TP{i}-scheduler",
            )

        num_tokenizers = server_args.num_tokenizer
        # DeTokenizer, only 1
        start(
            target=tokenize_worker,
            kwargs={
                "tokenizer_path": server_args.model_path,
                "addr": server_args.zmq_detokenizer_addr,
                "backend_addr": server_args.zmq_backend_addr,
                "frontend_addr": server_args.zmq_frontend_addr,
                "local_bs": 1,
                "create": server_args.tokenizer_create_addr,
                "tokenizer_id": num_tokenizers,
                "ack_queue": ack_queue,
            },
            daemon=False,
            name="minisgl-detokenizer-0",
        )
        for i in range(num_tokenizers):
            start(
                target=tokenize_worker,
                kwargs={
                    "tokenizer_path": server_args.model_path,
                    "addr": server_args.zmq_tokenizer_addr,
                    "backend_addr": server_args.zmq_backend_addr,
                    "frontend_addr": server_args.zmq_frontend_addr,
                    "local_bs": 1,
                    "create": server_args.tokenizer_create_addr,
                    "tokenizer_id": i,
                    "ack_queue": ack_queue,
                },
                daemon=False,
                name=f"minisgl-tokenizer-{i}",
            )

        state = get_global_state()
        threading.Thread(
            target=_exit_when_a_worker_fails,
            args=(procs, lambda: state.shutting_down),
            daemon=True,
        ).start()

        # Wait for acknowledgments from all worker processes:
        # - world_size schedulers (but only primary rank sends ack)
        # - num_tokenizers tokenizers
        # - 1 detokenizer
        # Total acks expected: 1 + num_tokenizers + 1 = num_tokenizers + 2
        for _ in range(num_tokenizers + 2):
            logger.info(ack_queue.get())

    run_api_server(server_args, start_subprocess, run_shell=run_shell)


if __name__ == "__main__":
    launch_server()
