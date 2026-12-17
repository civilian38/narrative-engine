"""add backdrop and emotion marker fields

Revision ID: e1f2a3b4c5d6
Revises: d9a4e6f1c3b2
Create Date: 2026-12-17 23:50:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'e1f2a3b4c5d6'
down_revision: Union[str, Sequence[str], None] = 'd9a4e6f1c3b2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table('template_narrative', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                'available_backdrops',
                sa.JSON(),
                nullable=False,
                server_default='[]',
            )
        )

    with op.batch_alter_table('template_character', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                'available_emotions',
                sa.JSON(),
                nullable=False,
                server_default='[]',
            )
        )

    with op.batch_alter_table('session_narrative', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                'available_backdrops',
                sa.JSON(),
                nullable=False,
                server_default='[]',
            )
        )
        batch_op.add_column(
            sa.Column(
                'current_backdrop',
                sa.String(length=30),
                nullable=True,
            )
        )
        batch_op.create_check_constraint(
            'ck_session_narrative_current_backdrop_length',
            'current_backdrop IS NULL OR length(current_backdrop) <= 30',
        )

    with op.batch_alter_table('session_character', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                'available_emotions',
                sa.JSON(),
                nullable=False,
                server_default='[]',
            )
        )
        batch_op.add_column(
            sa.Column(
                'current_emotion',
                sa.String(length=30),
                nullable=True,
            )
        )
        batch_op.create_check_constraint(
            'ck_session_character_current_emotion_length',
            'current_emotion IS NULL OR length(current_emotion) <= 30',
        )

    with op.batch_alter_table('session_turn', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                'backdrop',
                sa.String(length=30),
                nullable=True,
            )
        )
        batch_op.create_check_constraint(
            'ck_session_turn_backdrop_length',
            'backdrop IS NULL OR length(backdrop) <= 30',
        )

    with op.batch_alter_table('session_dialogue', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                'emotion',
                sa.String(length=30),
                nullable=True,
            )
        )
        batch_op.create_check_constraint(
            'ck_session_dialogue_emotion',
            "kind != 'Narration' OR emotion IS NULL",
        )
        batch_op.create_check_constraint(
            'ck_session_dialogue_emotion_length',
            'emotion IS NULL OR length(emotion) <= 30',
        )


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('session_dialogue', schema=None) as batch_op:
        batch_op.drop_constraint(
            'ck_session_dialogue_emotion_length',
            type_='check',
        )
        batch_op.drop_constraint(
            'ck_session_dialogue_emotion',
            type_='check',
        )
        batch_op.drop_column('emotion')

    with op.batch_alter_table('session_turn', schema=None) as batch_op:
        batch_op.drop_constraint(
            'ck_session_turn_backdrop_length',
            type_='check',
        )
        batch_op.drop_column('backdrop')

    with op.batch_alter_table('session_character', schema=None) as batch_op:
        batch_op.drop_constraint(
            'ck_session_character_current_emotion_length',
            type_='check',
        )
        batch_op.drop_column('current_emotion')
        batch_op.drop_column('available_emotions')

    with op.batch_alter_table('session_narrative', schema=None) as batch_op:
        batch_op.drop_constraint(
            'ck_session_narrative_current_backdrop_length',
            type_='check',
        )
        batch_op.drop_column('current_backdrop')
        batch_op.drop_column('available_backdrops')

    with op.batch_alter_table('template_character', schema=None) as batch_op:
        batch_op.drop_column('available_emotions')

    with op.batch_alter_table('template_narrative', schema=None) as batch_op:
        batch_op.drop_column('available_backdrops')
