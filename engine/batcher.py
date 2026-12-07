"""Continuous request scheduling with one model forward per active request."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from .scheduler import GenerationRequest, Scheduler

if TYPE_CHECKING:
    from .generator import TokenGenerator

logger = logging.getLogger(__name__)


class ContinuousBatcher:
    """Run model steps on one asyncio task and resolve each request independently."""

    def __init__(self, generator: TokenGenerator, max_batch_size: int = 8) -> None:
        self._gen = generator
        self._scheduler = Scheduler(max_batch_size=max_batch_size)
        self._futures: dict[str, asyncio.Future[str]] = {}
        self._running = False
        self._loop_task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._loop_task = asyncio.create_task(self._generate_loop())
        logger.info("ContinuousBatcher started")

    async def stop(self) -> None:
        self._running = False
        try:
            if self._loop_task:
                self._loop_task.cancel()
                try:
                    await self._loop_task
                except asyncio.CancelledError:
                    pass
        finally:
            self._loop_task = None
            for request_id in list(self._futures):
                self._scheduler.discard(request_id, "cancelled")
                self._forget(request_id).cancel()
        logger.info("ContinuousBatcher stopped")

    async def submit(self, request: GenerationRequest) -> str:
        """Submit a fresh request and await the generated text."""
        if not self._running:
            raise RuntimeError("ContinuousBatcher is not running")
        if request.request_id in self._futures or request.finished:
            raise ValueError("Generation request was already submitted")
        future = asyncio.get_running_loop().create_future()
        self._futures[request.request_id] = future
        self._scheduler.add(request)
        try:
            return await future
        except asyncio.CancelledError:
            if self._futures.get(request.request_id) is future:
                self._scheduler.discard(request.request_id, "cancelled")
                self._forget(request.request_id)
            raise

    def _forget(self, request_id: str) -> asyncio.Future[str]:
        self._gen.kv_cache.delete(request_id)
        return self._futures.pop(request_id)

    async def _generate_loop(self) -> None:
        eos_id = self._gen.eos_token_id()
        while self._running:
            active = self._scheduler.get_active_batch()
            if not active:
                await asyncio.sleep(0.001)
                continue

            eos_this_step: set[str] = set()
            for request in active:
                try:
                    if not request.generated_ids:
                        self._gen.prefill(request)
                        token = request.generated_ids[-1]
                    else:
                        token = self._gen.decode_step(request)
                    if token == eos_id:
                        eos_this_step.add(request.request_id)
                except Exception as error:
                    logger.exception("Error processing request %s", request.request_id)
                    self._scheduler.discard(request.request_id, "error")
                    future = self._forget(request.request_id)
                    if not future.done():
                        future.set_exception(error)

            self._scheduler.step(eos_ids=eos_this_step)
            for request in self._scheduler.pop_finished():
                future = self._forget(request.request_id)
                if not future.done():
                    try:
                        text = self._gen.decode_text(request.generated_ids)
                    except Exception as error:
                        request.finish_reason = "error"
                        future.set_exception(error)
                    else:
                        future.set_result(text)

            await asyncio.sleep(0)
