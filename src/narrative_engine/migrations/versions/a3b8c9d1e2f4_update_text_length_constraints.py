"""update text length constraints

Revision ID: a3b8c9d1e2f4
Revises: 0e5e7b6e9383
Create Date: 2026-11-30 18:45:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a3b8c9d1e2f4'
down_revision: Union[str, Sequence[str], None] = '0e5e7b6e9383'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table('template_narrative', schema=None) as batch_op:
        batch_op.alter_column(
            'initial_situation',
            existing_type=sa.Text(),
            type_=sa.String(length=1000),
            existing_nullable=False,
        )
        batch_op.create_check_constraint(
            'ck_template_narrative_initial_situation_length',
            'length(initial_situation) <= 1000',
        )

    with op.batch_alter_table('template_character', schema=None) as batch_op:
        batch_op.alter_column(
            'initial_status',
            existing_type=sa.Text(),
            type_=sa.String(length=500),
            existing_nullable=False,
        )
        batch_op.create_check_constraint(
            'ck_template_character_initial_status_length',
            'length(initial_status) <= 500',
        )

    with op.batch_alter_table('session_narrative', schema=None) as batch_op:
        batch_op.alter_column(
            'situation',
            existing_type=sa.Text(),
            type_=sa.String(length=1000),
            existing_nullable=False,
        )
        batch_op.create_check_constraint(
            'ck_session_narrative_situation_length',
            'length(situation) <= 1000',
        )

    with op.batch_alter_table('session_character', schema=None) as batch_op:
        batch_op.alter_column(
            'status',
            existing_type=sa.Text(),
            type_=sa.String(length=500),
            existing_nullable=False,
        )
        batch_op.create_check_constraint(
            'ck_session_character_status_length',
            'length(status) <= 500',
        )

    with op.batch_alter_table('session_character_memory', schema=None) as batch_op:
        batch_op.alter_column(
            'memory',
            existing_type=sa.Text(),
            type_=sa.String(length=300),
            existing_nullable=False,
        )
        batch_op.create_check_constraint(
            'ck_session_character_memory_length',
            'length(memory) <= 300',
        )

    with op.batch_alter_table('session_character_opinion', schema=None) as batch_op:
        batch_op.alter_column(
            'opinion',
            existing_type=sa.String(length=150),
            type_=sa.String(length=300),
            existing_nullable=False,
        )
        batch_op.create_check_constraint(
            'ck_session_character_opinion_length',
            'length(opinion) <= 300',
        )


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('session_character_opinion', schema=None) as batch_op:
        batch_op.drop_constraint('ck_session_character_opinion_length', type_='check')
        batch_op.alter_column(
            'opinion',
            existing_type=sa.String(length=300),
            type_=sa.String(length=150),
            existing_nullable=False,
        )

    with op.batch_alter_table('session_character_memory', schema=None) as batch_op:
        batch_op.drop_constraint('ck_session_character_memory_length', type_='check')
        batch_op.alter_column(
            'memory',
            existing_type=sa.String(length=300),
            type_=sa.Text(),
            existing_nullable=False,
        )

    with op.batch_alter_table('session_character', schema=None) as batch_op:
        batch_op.drop_constraint('ck_session_character_status_length', type_='check')
        batch_op.alter_column(
            'status',
            existing_type=sa.String(length=500),
            type_=sa.Text(),
            existing_nullable=False,
        )

    with op.batch_alter_table('session_narrative', schema=None) as batch_op:
        batch_op.drop_constraint('ck_session_narrative_situation_length', type_='check')
        batch_op.alter_column(
            'situation',
            existing_type=sa.String(length=1000),
            type_=sa.Text(),
            existing_nullable=False,
        )

    with op.batch_alter_table('template_character', schema=None) as batch_op:
        batch_op.drop_constraint('ck_template_character_initial_status_length', type_='check')
        batch_op.alter_column(
            'initial_status',
            existing_type=sa.String(length=500),
            type_=sa.Text(),
            existing_nullable=False,
        )

    with op.batch_alter_table('template_narrative', schema=None) as batch_op:
        batch_op.drop_constraint('ck_template_narrative_initial_situation_length', type_='check')
        batch_op.alter_column(
            'initial_situation',
            existing_type=sa.String(length=1000),
            type_=sa.Text(),
            existing_nullable=False,
        )
