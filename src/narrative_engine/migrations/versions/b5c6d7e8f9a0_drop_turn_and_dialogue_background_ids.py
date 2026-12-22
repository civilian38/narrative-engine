"""drop turn and dialogue background history columns

Revision ID: b5c6d7e8f9a0
Revises: a4b5c6d7e8f9
Create Date: 2026-12-22 14:35:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b5c6d7e8f9a0'
down_revision: Union[str, Sequence[str], None] = 'a4b5c6d7e8f9'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Drop per-turn and per-dialogue background history columns and constraints."""
    with op.batch_alter_table('session_dialogue', schema=None, recreate='always') as batch_op:
        batch_op.drop_constraint('fk_session_dialogue_speaker_background_owner', type_='foreignkey')
        batch_op.drop_constraint('fk_session_dialogue_speaker_background_id', type_='foreignkey')
        batch_op.drop_constraint('ck_session_dialogue_speaker_background', type_='check')
        batch_op.drop_column('speaker_background_id')

    with op.batch_alter_table('session_turn', schema=None, recreate='always') as batch_op:
        batch_op.drop_constraint('fk_session_turn_background_session', type_='foreignkey')
        batch_op.drop_constraint('fk_session_turn_background_id', type_='foreignkey')
        batch_op.drop_column('background_id')


def downgrade() -> None:
    """Restore per-turn and per-dialogue background history columns and constraints."""
    connection = op.get_bind()

    with op.batch_alter_table('session_turn', schema=None, recreate='always') as batch_op:
        batch_op.add_column(sa.Column('background_id', sa.Integer(), nullable=True))

    connection.execute(
        sa.text(
            'UPDATE session_turn '
            'SET background_id = ('
            '    SELECT sn.background_id '
            '    FROM session_narrative sn '
            '    WHERE sn.id = session_turn.session_narrative_id'
            ')'
        )
    )

    with op.batch_alter_table('session_turn', schema=None, recreate='always') as batch_op:
        batch_op.alter_column(
            'background_id',
            existing_type=sa.Integer(),
            nullable=False,
        )
        batch_op.create_foreign_key(
            'fk_session_turn_background_id',
            'session_narrative_background',
            ['background_id'],
            ['id'],
            ondelete='NO ACTION',
            deferrable=True,
            initially='DEFERRED',
        )
        batch_op.create_foreign_key(
            'fk_session_turn_background_session',
            'session_narrative_background',
            ['session_narrative_id', 'background_id'],
            ['session_narrative_id', 'id'],
            ondelete='NO ACTION',
            deferrable=True,
            initially='DEFERRED',
        )

    with op.batch_alter_table('session_dialogue', schema=None, recreate='always') as batch_op:
        batch_op.add_column(sa.Column('speaker_background_id', sa.Integer(), nullable=True))

    connection.execute(
        sa.text(
            "UPDATE session_dialogue "
            "SET speaker_background_id = ("
            "    SELECT sc.background_id "
            "    FROM session_character sc "
            "    WHERE sc.id = session_dialogue.speaker_id"
            ") "
            "WHERE kind = 'Dialogue'"
        )
    )

    with op.batch_alter_table('session_dialogue', schema=None, recreate='always') as batch_op:
        batch_op.create_check_constraint(
            'ck_session_dialogue_speaker_background',
            "(kind = 'Dialogue' AND speaker_background_id IS NOT NULL) "
            "OR (kind = 'Narration' AND speaker_background_id IS NULL)",
        )
        batch_op.create_foreign_key(
            'fk_session_dialogue_speaker_background_id',
            'session_character_background',
            ['speaker_background_id'],
            ['id'],
            ondelete='NO ACTION',
            deferrable=True,
            initially='DEFERRED',
        )
        batch_op.create_foreign_key(
            'fk_session_dialogue_speaker_background_owner',
            'session_character_background',
            ['speaker_id', 'speaker_background_id'],
            ['session_character_id', 'id'],
            ondelete='NO ACTION',
            deferrable=True,
            initially='DEFERRED',
        )
