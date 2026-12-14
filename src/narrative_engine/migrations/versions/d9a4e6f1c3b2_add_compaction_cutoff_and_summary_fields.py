"""add compaction cutoff index and pre-cutoff summary fields

Revision ID: d9a4e6f1c3b2
Revises: c7e1f4a2b8d9
Create Date: 2026-12-10 17:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd9a4e6f1c3b2'
down_revision: Union[str, Sequence[str], None] = 'c7e1f4a2b8d9'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table('session_narrative', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                'story_cutoff_index',
                sa.Integer(),
                nullable=False,
                server_default='0',
            )
        )
        batch_op.add_column(
            sa.Column(
                'pre_cutoff_story_summary',
                sa.String(length=1200),
                nullable=True,
            )
        )
        batch_op.create_check_constraint(
            'ck_session_narrative_story_cutoff_index',
            'story_cutoff_index >= 0',
        )
        batch_op.create_check_constraint(
            'ck_session_narrative_pre_cutoff_story_summary_length',
            'pre_cutoff_story_summary IS NULL OR length(pre_cutoff_story_summary) <= 1200',
        )

    with op.batch_alter_table('session_character', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                'memory_cutoff_index',
                sa.Integer(),
                nullable=False,
                server_default='0',
            )
        )
        batch_op.add_column(
            sa.Column(
                'pre_cutoff_memory_summary',
                sa.String(length=900),
                nullable=True,
            )
        )
        batch_op.create_check_constraint(
            'ck_session_character_memory_cutoff_index',
            'memory_cutoff_index >= 0',
        )
        batch_op.create_check_constraint(
            'ck_session_character_pre_cutoff_memory_summary_length',
            'pre_cutoff_memory_summary IS NULL OR length(pre_cutoff_memory_summary) <= 900',
        )


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('session_character', schema=None) as batch_op:
        batch_op.drop_constraint(
            'ck_session_character_pre_cutoff_memory_summary_length',
            type_='check',
        )
        batch_op.drop_constraint(
            'ck_session_character_memory_cutoff_index',
            type_='check',
        )
        batch_op.drop_column('pre_cutoff_memory_summary')
        batch_op.drop_column('memory_cutoff_index')

    with op.batch_alter_table('session_narrative', schema=None) as batch_op:
        batch_op.drop_constraint(
            'ck_session_narrative_pre_cutoff_story_summary_length',
            type_='check',
        )
        batch_op.drop_constraint(
            'ck_session_narrative_story_cutoff_index',
            type_='check',
        )
        batch_op.drop_column('pre_cutoff_story_summary')
        batch_op.drop_column('story_cutoff_index')
