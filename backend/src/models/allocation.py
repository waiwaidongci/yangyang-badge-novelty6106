from sqlalchemy import JSON, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class AllocationScope(Base):
    __tablename__ = 'allocation_scopes'

    id: Mapped[int] = mapped_column(primary_key=True)
    scope_key: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    updated_at: Mapped[str | None] = mapped_column(String(32), nullable=True)


class LotAllocationRecord(Base):
    __tablename__ = 'lot_allocation_records'
    __table_args__ = (UniqueConstraint('scope_key', 'bench_lot', name='uq_lot_allocation_scope_lot'),)

    id: Mapped[int] = mapped_column(primary_key=True)
    scope_key: Mapped[str] = mapped_column(String(80), index=True, default='default')
    bench_lot: Mapped[str] = mapped_column(String(80), index=True)
    planned_use: Mapped[str | None] = mapped_column(String(20), nullable=True)
    assigned_use: Mapped[str | None] = mapped_column(String(20), nullable=True)
    locked_use: Mapped[str | None] = mapped_column(String(20), nullable=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey('analysis_runs.id'), nullable=True)
    profile: Mapped[dict] = mapped_column(JSON, default=dict)
    version: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
