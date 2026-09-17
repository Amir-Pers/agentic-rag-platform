from __future__ import annotations

import asyncio

from channels.generic.websocket import AsyncJsonWebsocketConsumer

from agent.agent import create_hotel_agent, create_generic_agent


AGENT_MODE_ID = 1  # 1 = hotel_agent, 2 = generic_agent


_agent = None

HOTEL_TOOL_NAMES = {
    "search_hotels",
    "search_rooms",
    "check_room_availability",
    "get_customer_bookings",
    "get_booking",
    "get_weather_tool",
    "search_hotel_knowledge_tool",
    "convert_date_to_gregorian_tool",
    "query_database_tool",
}

GENERIC_TOOL_NAMES = {
    "get_weather_tool",
    "convert_date_to_gregorian_tool",
    "search_knowledge_base_tool",
    "query_database_tool",
}

KNOWN_TOOL_NAMES = (
    HOTEL_TOOL_NAMES if AGENT_MODE_ID == 1 else GENERIC_TOOL_NAMES
)


def get_agent():
    global _agent
    if _agent is None:
        if AGENT_MODE_ID == 1:
            _agent = create_hotel_agent()
        elif AGENT_MODE_ID == 2:
            _agent = create_generic_agent()
        else:
            raise ValueError(f"Unknown AGENT_MODE_ID: {AGENT_MODE_ID}")
    return _agent


class HotelAgentConsumer(AsyncJsonWebsocketConsumer):
    async def connect(self):
        self._agent_task: asyncio.Task | None = None
        await self.accept()

    async def disconnect(self, close_code):
        if self._agent_task and not self._agent_task.done():
            self._agent_task.cancel()

    async def receive_json(self, content, **kwargs):
        msg_type = content.get("type")

        if msg_type == "stop_generation":
            if self._agent_task and not self._agent_task.done():
                self._agent_task.cancel()
            return

        question = (content.get("message") or "").strip()

        if not question:
            await self.send_json({
                "type": "error",
                "message": "پیام خالی است.",
            })
            return

        if self._agent_task and not self._agent_task.done():
            self._agent_task.cancel()

        self._agent_task = asyncio.create_task(
            self._run_agent_safely(question)
        )

    async def _run_agent_safely(self, question: str):
        try:
            await self.run_agent(question)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.send_json({
                "type": "error",
                "message": str(exc),
            })

    async def run_agent(self, question: str):
        agent = get_agent()
        sources = []
        tool_run_ids: set[str] = set()

        event_stream = agent.astream_events(
            {"messages": [{"role": "user", "content": question}]},
            version="v2",
        )

        try:
            async for event in event_stream:
                kind = event.get("event")
                run_id = str(event.get("run_id"))
                parent_ids = {str(p) for p in event.get("parent_ids", [])}

                if kind == "on_tool_start":
                    if event["name"] not in KNOWN_TOOL_NAMES:
                        continue  

                    tool_run_ids.add(run_id)

                    await self.send_json({
                        "type": "tool_call",
                        "call_id": run_id,
                        "tool": event["name"],
                        "input": event["data"].get("input"),
                    })

                elif kind == "on_tool_end":
                    if event["name"] not in KNOWN_TOOL_NAMES:
                        continue

                    output = event["data"].get("output")
                    output_text = getattr(output, "content", output)

                    await self.send_json({
                        "type": "tool_result",
                        "call_id": run_id,
                        "tool": event["name"],
                        "output": str(output_text),
                    })

                    if event["name"] == "search_hotel_knowledge_tool":
                        sources.extend(_extract_sources(output))

                elif kind == "on_chat_model_stream":
                    if parent_ids & tool_run_ids:
                        continue

                    chunk = event["data"]["chunk"]
                    text = getattr(chunk, "content", "")

                    if text:
                        await self.send_json({
                            "type": "answer_chunk",
                            "run_id": run_id,
                            "content": text,
                        })

                elif kind == "on_chat_model_end":
                    if parent_ids & tool_run_ids:
                        continue

                    message = event["data"].get("output")
                    tool_calls = getattr(message, "tool_calls", None)

                    await self.send_json({
                        "type": "answer_end",
                        "run_id": run_id,
                        "discard": bool(tool_calls),
                    })

        except asyncio.CancelledError:
            await event_stream.aclose()
            raise

        if sources:
            await self.send_json({
                "type": "sources",
                "sources": _dedupe_sources(sources),
            })

        await self.send_json({"type": "done"})


def _extract_sources(tool_output) -> list[dict]:
    sources = []
    metadata_list = getattr(tool_output, "artifact", None) or []

    for chunk_meta in metadata_list:
        sources.append({
            "file": chunk_meta.get("file"),
            "page": chunk_meta.get("page"),
        })

    return sources


def _dedupe_sources(sources: list[dict]) -> list[dict]:
    seen = set()
    unique = []

    for source in sources:
        key = (source.get("file"), source.get("page"))

        if key in seen:
            continue

        seen.add(key)
        unique.append(source)

    return unique