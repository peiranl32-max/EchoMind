"""Redis working-memory list shared by EchoMind conversation runtimes."""

import json


def working_key(user_id: str, conv_id: str) -> str:
    return f"wm:{user_id}:{conv_id}"


async def append_turn(redis, key: str, turn: dict, *, limit: int | None = None) -> None:
    if limit is None:
        await redis.lpush(key, json.dumps(turn))
        await redis.expire(key, 86400)
        return
    async with redis.pipeline(transaction=True) as pipe:
        pipe.lpush(key, json.dumps(turn))
        pipe.ltrim(key, 0, limit - 1)
        pipe.expire(key, 86400)
        await pipe.execute()


async def read_turns(redis, key: str, limit: int) -> list[dict]:
    rows = await redis.lrange(key, 0, limit - 1)
    return [json.loads(row) for row in reversed(rows)]
