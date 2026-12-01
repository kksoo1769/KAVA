"""세션별 대화를 DB에 보관. 서버를 다시 시작해도 대화가 남는다.

DB는 표 세 개로 이루어진다.
- conversations: 대화(세션) 하나가 한 줄
- images: 대화에 붙은 입력 이미지 한 장이 한 줄(넣은 순서, 종류, OCR 글자)
- messages: 메시지 하나가 한 줄(대화 안의 순서, 역할, 내용, 생각 과정)
"""
import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy import ForeignKey, create_engine, make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship
from sqlalchemy.pool import StaticPool

from kava_api.domain import (
    AttachedImage,
    ConversationState,
    ImageRef,
    Message,
    OcrCache,
    ReasoningStep,
    ToolStep,
    TraceStep,
)
from kava_api.errors import SessionBusy, SessionNotFound

# 주소를 주지 않으면 쓰는 메모리 DB(테스트용). 서버를 끄면 사라진다.
MEMORY_DB_URL = "sqlite://"


class Base(DeclarativeBase):
    """테이블 모델들의 공통 부모."""


class ImageRecord(Base):
    """images 테이블의 한 줄. 대화에 붙은 입력 이미지 한 장이 한 줄이다."""
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("conversations.session_id")) # 어느 대화의 이미지인지
    position: Mapped[int] # 사용자가 넣은 순서
    img_id: Mapped[str]
    img_path: Mapped[str]
    kind: Mapped[str] # 아직 분류하지 않았으면 ""
    ocr_text: Mapped[str | None] # 문서 모드 OCR 이 성공한 적이 없으면 None


class MessageRecord(Base):
    """messages 테이블의 한 줄. 메시지 하나가 한 줄이다."""
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("conversations.session_id")) # 어느 대화의 메시지인지
    position: Mapped[int] # 대화 안에서의 순서
    role: Mapped[str]
    content: Mapped[str]
    trace_json: Mapped[str] = mapped_column(default="[]") # 생각 과정을 JSON 글로 바꿔 저장한다


class ConversationRecord(Base):
    """conversations 테이블의 한 줄. 세션 하나가 한 줄이다."""
    __tablename__ = "conversations"

    session_id: Mapped[str] = mapped_column(primary_key=True)
    # 목록에서 빠진 이미지, 메시지와 세션을 지울 때의 이미지, 메시지를 함께 지운다
    images: Mapped[list[ImageRecord]] = relationship(
        order_by=ImageRecord.position, cascade="all, delete-orphan"
    )
    messages: Mapped[list[MessageRecord]] = relationship(
        order_by=MessageRecord.position, cascade="all, delete-orphan"
    )


def trace_to_json(trace: tuple[TraceStep, ...]) -> str:
    """생각 과정 단계들을 DB에 넣을 JSON 글로 바꾼다. 단계마다 type 으로 종류를 적는다."""
    items = []
    for step in trace:
        if isinstance(step, ReasoningStep):
            items.append({"type": "reasoning", "text": step.text})
        else:
            items.append({
                "type": "tool",
                "call_id": step.call_id,
                "name": step.name,
                "args": step.args,
                "result": step.result,
                "ok": step.ok,
                "image_id": step.image_id,
            })
    return json.dumps(items, ensure_ascii=False)


def trace_from_json(text: str) -> tuple[TraceStep, ...]:
    """DB에서 읽은 JSON 글을 생각 과정 단계들로 되돌린다."""
    steps = []
    for item in json.loads(text):
        if item["type"] == "reasoning":
            steps.append(ReasoningStep(text=item["text"]))
        else:
            steps.append(ToolStep(
                call_id=item["call_id"],
                name=item["name"],
                args=item["args"],
                result=item["result"],
                ok=item["ok"],
                image_id=item["image_id"],
            ))
    return tuple(steps)


def to_state(record: ConversationRecord) -> ConversationState:
    """DB에서 읽은 행을 대화 상태로 변환."""
    images = []
    for row in record.images:
        images.append(AttachedImage(
            ref=ImageRef(id=row.img_id, path=row.img_path),
            kind=row.kind,
            ocr_cache=OcrCache(text=row.ocr_text) if row.ocr_text is not None else None,
        ))
    messages = []
    for row in record.messages:
        messages.append(Message(role=row.role, content=row.content, trace=trace_from_json(row.trace_json)))
    return ConversationState(session_id=record.session_id, messages=messages, images=images)


def save(db: Session, state: ConversationState) -> None:
    """대화 상태를 행에 옮겨 적는다. 이미지와 메시지 목록은 통째로 바꾼다."""
    record = db.get(ConversationRecord, state.session_id)
    if record is None: # 첫 턴이면 새 행을 만든다
        record = ConversationRecord(session_id=state.session_id)
        db.add(record)
    record.images = [
        ImageRecord(
            position=index,
            img_id=image.ref.id,
            img_path=image.ref.path,
            kind=image.kind,
            ocr_text=image.ocr_cache.text if image.ocr_cache is not None else None,
        )
        for index, image in enumerate(state.images)
    ]
    record.messages = [
        MessageRecord(position=index, role=message.role, content=message.content,
                      trace_json=trace_to_json(message.trace))
        for index, message in enumerate(state.messages)
    ]


class ConversationStore:
    """그래프에서 대신 대화를 관리하는 객체.

    아래의 Session은 SQLAlchemy가 DB 작업 한 번을 묶는 단위로, 대화 세션과는 다르다."""
    def __init__(self, db_url: str = MEMORY_DB_URL) -> None:
        if db_url == MEMORY_DB_URL:
            # 메모리 DB는 연결마다 따로 생긴다. 요청을 처리하는 스레드가 달라도 같은 DB를 보도록 연결 하나를 함께 쓴다.
            self._engine = create_engine(db_url, poolclass=StaticPool, connect_args={"check_same_thread": False})
        else:
            url = make_url(db_url)
            if url.get_backend_name() == "sqlite": # SQLite는 파일은 만들지만 폴더는 만들지 않는다
                Path(url.database).parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_engine(url)
        Base.metadata.create_all(self._engine) # 없는 테이블만 만든다
        self._locks: dict[str, asyncio.Lock] = {} # 잠금은 재시작하면 풀려야 하므로 메모리에 둔다

    def _load(self, session_id: str) -> ConversationState | None:
        """저장된 대화를 읽고, 없으면 None 반환."""
        with Session(self._engine) as db:
            record = db.get(ConversationRecord, session_id)
            return to_state(record) if record is not None else None

    @asynccontextmanager
    async def lease(self, session_id: str) -> AsyncGenerator[ConversationState]:
        """세션을 잠근 상태로 DB에서 읽어 제공하고 정상 종료 시 저장."""
        lock = self._locks.get(session_id) # session_id가 있으면 반환
        if lock is None: # 없으면 Lock 생성 후 기록
            lock = self._locks[session_id] = asyncio.Lock()
        if lock.locked(): # 사용자가 실수로 두 번 눌렀을 때 거절하고, 이미 처리 중임을 전달.
            raise SessionBusy(f"세션 {session_id}가 이미 처리 중입니다.")

        try:
            async with lock: # 동시 사용 방지
                working = self._load(session_id) or ConversationState(session_id=session_id)
                yield working # 예외 발생 시 저장하지 않으므로 자동 롤백

                with Session(self._engine) as db: # 커밋
                    save(db, working)
                    db.commit()
        finally:
            if self._load(session_id) is None: # 첫 턴이 실패해 저장된 적 없는 세션이면 잠금도 지운다
                self._locks.pop(session_id, None)

    async def get(self, session_id: str) -> ConversationState:
        """정상 확정된 대화를 읽어 반환하고, 없으면 SessionNotFound 예외를 뱉는다."""
        state = self._load(session_id)
        if state is None:
            raise SessionNotFound(f"세션 {session_id}가 존재하지 않습니다.")
        return state

    async def delete(self, session_id: str) -> bool:
        """존재하는 세션은 삭제하고, 삭제 유무 반환.

        처리 중인 세션은 지우지 않고 SessionBusy를 뱉는다."""
        lock = self._locks.get(session_id)
        if lock is not None and lock.locked(): # 처리 중인 세션이면
            raise SessionBusy(f"세션 {session_id}가 이미 처리 중입니다.")
        self._locks.pop(session_id, None)
        with Session(self._engine) as db:
            record = db.get(ConversationRecord, session_id)
            if record is None:
                return False
            db.delete(record) # cascade 설정으로 이미지와 메시지 행도 함께 지워진다
            db.commit()
            return True
