"""add event_summary to session_turn and expand memory length limit

Revision ID: c7e1f4a2b8d9
Revises: b4c9d2e3f5a6
Create Date: 2026-12-09 23:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c7e1f4a2b8d9'
down_revision: Union[str, Sequence[str], None] = 'b4c9d2e3f5a6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table('session_turn', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                'event_summary',
                sa.String(length=400),
                nullable=False,
                server_default='',
            )
        )
        batch_op.create_check_constraint(
            'ck_session_turn_event_summary_length',
            'length(event_summary) <= 400',
        )

    with op.batch_alter_table('session_character_memory', schema=None) as batch_op:
        batch_op.drop_constraint('ck_session_character_memory_length', type_='check')
        batch_op.alter_column(
            'memory',
            existing_type=sa.String(length=300),
            type_=sa.String(length=500),
            existing_nullable=False,
        )
        batch_op.create_check_constraint(
            'ck_session_character_memory_length',
            'length(memory) <= 500',
        )


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('session_character_memory', schema=None) as batch_op:
        batch_op.drop_constraint('ck_session_character_memory_length', type_='check')
        batch_op.alter_column(
            'memory',
            existing_type=sa.String(length=500),
            type_=sa.String(length=300),
            existing_nullable=False,
        )
        batch_op.create_check_constraint(
            'ck_session_character_memory_length',
            'length(memory) <= 300',
        )

    with op.batch_alter_table('session_turn', schema=None) as batch_op:
        batch_op.drop_constraint('ck_session_turn_event_summary_length', type_='check')
        batch_op.drop_column('event_summary')
