import asyncio

import pytest

from engine.batcher import ContinuousBatcher
from engine.kv_cache import KVCacheManager
from engine.scheduler import GenerationRequest


class StubGenerator:
    def __init__(self):
        self.kv_cache = KVCacheManager()
        self.prefilled = asyncio.Event()
        self.decode_steps = 0

    def prefill(self, request):
        self.kv_cache.put(request.request_id, [], seq_len=1)
        request.generated_ids.append(0 if request.prompt == "eos" else 1)
        self.prefilled.set()

    def decode_step(self, request):
        self.decode_steps += 1
        request.generated_ids.append(2)
        return 2

    def eos_token_id(self):
        return 0

    def decode_text(self, ids):
        if ids == [1]:
            raise ValueError("tokenizer rejected sequence")
        return ", ".join(map(str, ids))


def test_eos_from_prefill_ends_request_without_decode():
    async def scenario():
        gen = StubGenerator()
        batcher = ContinuousBatcher(gen)
        await batcher.start()
        try:
            request = GenerationRequest(prompt="eos")
            assert await asyncio.wait_for(batcher.submit(request), timeout=1) == "0"
            assert request.finish_reason == "eos"
            assert gen.decode_steps == 0
            assert gen.kv_cache.size() == 0
        finally:
            await batcher.stop()

    asyncio.run(scenario())


def test_cancellation_releases_active_slot_and_drops_queued_request():
    async def scenario():
        gen = StubGenerator()
        batcher = ContinuousBatcher(gen, max_batch_size=1)
        await batcher.start()
        try:
            active = GenerationRequest(prompt="active", max_new_tokens=10_000)
            queued = GenerationRequest(prompt="queued")
            active_task = asyncio.create_task(batcher.submit(active))
            queued_task = asyncio.create_task(batcher.submit(queued))
            await asyncio.wait_for(gen.prefilled.wait(), timeout=1)
            queued_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued_task
            active_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await active_task
            assert queued.generated_ids == []
            assert active.finish_reason == queued.finish_reason == "cancelled"
            assert gen.kv_cache.size() == 0
            result = await asyncio.wait_for(
                batcher.submit(GenerationRequest(prompt="eos")), timeout=1
            )
            assert result == "0"
        finally:
            await batcher.stop()

    asyncio.run(scenario())


def test_shutdown_releases_work_and_allows_restart():
    async def scenario():
        gen = StubGenerator()
        batcher = ContinuousBatcher(gen, max_batch_size=1)
        await batcher.start()
        active = GenerationRequest(prompt="active", max_new_tokens=10_000)
        queued = GenerationRequest(prompt="queued")
        tasks = [asyncio.create_task(batcher.submit(req)) for req in (active, queued)]
        await asyncio.wait_for(gen.prefilled.wait(), timeout=1)
        await batcher.stop()
        for task in tasks:
            with pytest.raises(asyncio.CancelledError):
                await task
        assert active.finish_reason == queued.finish_reason == "cancelled"
        assert gen.kv_cache.size() == 0
        await batcher.start()
        try:
            assert await asyncio.wait_for(
                batcher.submit(GenerationRequest(prompt="eos")), timeout=1
            ) == "0"
        finally:
            await batcher.stop()

    asyncio.run(scenario())


def test_tokenizer_failure_does_not_stop_the_worker():
    async def scenario():
        gen = StubGenerator()
        batcher = ContinuousBatcher(gen)
        await batcher.start()
        try:
            request = GenerationRequest(prompt="bad", max_new_tokens=1)
            with pytest.raises(ValueError, match="tokenizer rejected sequence"):
                await asyncio.wait_for(batcher.submit(request), timeout=1)
            assert request.finish_reason == "error"
            assert gen.kv_cache.size() == 0
            assert await asyncio.wait_for(
                batcher.submit(GenerationRequest(prompt="eos")), timeout=1
            ) == "0"
        finally:
            await batcher.stop()

    asyncio.run(scenario())
