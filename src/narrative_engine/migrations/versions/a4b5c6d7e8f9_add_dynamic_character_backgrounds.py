"""add dynamic character backgrounds and transitions

Revision ID: a4b5c6d7e8f9
Revises: f2a3b4c5d6e7
Create Date: 2026-12-21 23:55:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a4b5c6d7e8f9'
down_revision: Union[str, Sequence[str], None] = 'f2a3b4c5d6e7'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

MAX_CHARACTER_BACKGROUND_LENGTH = 1000
MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH = 500


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'template_character_background',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('background', sa.String(length=MAX_CHARACTER_BACKGROUND_LENGTH), nullable=False),
        sa.Column('template_character_id', sa.Integer(), nullable=False),
        sa.CheckConstraint(
            f'length(background) <= {MAX_CHARACTER_BACKGROUND_LENGTH}',
            name='ck_template_character_background_length',
        ),
        sa.ForeignKeyConstraint(
            ['template_character_id'],
            ['template_character.id'],
            ondelete='CASCADE',
        ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'template_character_id',
            'id',
            name='uq_template_character_background_owner_id',
        ),
    )

    op.create_table(
        'template_character_background_transition',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('template_character_id', sa.Integer(), nullable=False),
        sa.Column('from_background_id', sa.Integer(), nullable=False),
        sa.Column('to_background_id', sa.Integer(), nullable=False),
        sa.Column(
            'condition',
            sa.String(length=MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH),
            nullable=False,
        ),
        sa.CheckConstraint(
            'from_background_id != to_background_id',
            name='ck_template_character_bg_transition_no_self',
        ),
        sa.CheckConstraint(
            f'length(condition) <= {MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH}',
            name='ck_template_character_bg_transition_condition_length',
        ),
        sa.ForeignKeyConstraint(
            ['template_character_id'],
            ['template_character.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['from_background_id'],
            ['template_character_background.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['to_background_id'],
            ['template_character_background.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['template_character_id', 'from_background_id'],
            [
                'template_character_background.template_character_id',
                'template_character_background.id',
            ],
            ondelete='CASCADE',
            name='fk_template_char_bg_transition_from_owner',
        ),
        sa.ForeignKeyConstraint(
            ['template_character_id', 'to_background_id'],
            [
                'template_character_background.template_character_id',
                'template_character_background.id',
            ],
            ondelete='CASCADE',
            name='fk_template_char_bg_transition_to_owner',
        ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'from_background_id',
            'to_background_id',
            name='uq_template_character_bg_transition_pair',
        ),
    )

    op.create_table(
        'session_character_background',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('background', sa.String(length=MAX_CHARACTER_BACKGROUND_LENGTH), nullable=False),
        sa.Column('session_character_id', sa.Integer(), nullable=False),
        sa.CheckConstraint(
            f'length(background) <= {MAX_CHARACTER_BACKGROUND_LENGTH}',
            name='ck_session_character_background_length',
        ),
        sa.ForeignKeyConstraint(
            ['session_character_id'],
            ['session_character.id'],
            ondelete='CASCADE',
        ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'session_character_id',
            'id',
            name='uq_session_character_background_owner_id',
        ),
    )

    op.create_table(
        'session_character_background_transition',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('session_character_id', sa.Integer(), nullable=False),
        sa.Column('from_background_id', sa.Integer(), nullable=False),
        sa.Column('to_background_id', sa.Integer(), nullable=False),
        sa.Column(
            'condition',
            sa.String(length=MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH),
            nullable=False,
        ),
        sa.CheckConstraint(
            'from_background_id != to_background_id',
            name='ck_session_character_bg_transition_no_self',
        ),
        sa.CheckConstraint(
            f'length(condition) <= {MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH}',
            name='ck_session_character_bg_transition_condition_length',
        ),
        sa.ForeignKeyConstraint(
            ['session_character_id'],
            ['session_character.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['from_background_id'],
            ['session_character_background.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['to_background_id'],
            ['session_character_background.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['session_character_id', 'from_background_id'],
            [
                'session_character_background.session_character_id',
                'session_character_background.id',
            ],
            ondelete='CASCADE',
            name='fk_session_char_bg_transition_from_owner',
        ),
        sa.ForeignKeyConstraint(
            ['session_character_id', 'to_background_id'],
            [
                'session_character_background.session_character_id',
                'session_character_background.id',
            ],
            ondelete='CASCADE',
            name='fk_session_char_bg_transition_to_owner',
        ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'from_background_id',
            'to_background_id',
            name='uq_session_character_bg_transition_pair',
        ),
    )

    connection = op.get_bind()

    template_char_rows = connection.execute(
        sa.text('SELECT id, background_description FROM template_character ORDER BY id')
    ).fetchall()
    template_char_bg_map: dict[int, int] = {}
    for row in template_char_rows:
        bg_text = (row.background_description or '')[:MAX_CHARACTER_BACKGROUND_LENGTH]
        result = connection.execute(
            sa.text(
                'INSERT INTO template_character_background '
                '(background, template_character_id) '
                'VALUES (:background, :template_character_id)'
            ),
            {'background': bg_text, 'template_character_id': row.id},
        )
        template_char_bg_map[row.id] = int(result.lastrowid)

    session_char_rows = connection.execute(
        sa.text('SELECT id, background_description FROM session_character ORDER BY id')
    ).fetchall()
    session_char_bg_map: dict[int, int] = {}
    for row in session_char_rows:
        bg_text = (row.background_description or '')[:MAX_CHARACTER_BACKGROUND_LENGTH]
        result = connection.execute(
            sa.text(
                'INSERT INTO session_character_background '
                '(background, session_character_id) '
                'VALUES (:background, :session_character_id)'
            ),
            {'background': bg_text, 'session_character_id': row.id},
        )
        session_char_bg_map[row.id] = int(result.lastrowid)

    with op.batch_alter_table('template_character', schema=None, recreate='always') as batch_op:
        batch_op.add_column(sa.Column('initial_background_id', sa.Integer(), nullable=True))
        batch_op.drop_column('background_description')
        batch_op.create_foreign_key(
            'fk_template_character_initial_background',
            'template_character_background',
            ['id', 'initial_background_id'],
            ['template_character_id', 'id'],
            ondelete='NO ACTION',
            deferrable=True,
            initially='DEFERRED',
        )

    for char_id, bg_id in template_char_bg_map.items():
        connection.execute(
            sa.text(
                'UPDATE template_character '
                'SET initial_background_id = :bg_id '
                'WHERE id = :char_id'
            ),
            {'bg_id': bg_id, 'char_id': char_id},
        )

    with op.batch_alter_table('session_character', schema=None, recreate='always') as batch_op:
        batch_op.add_column(sa.Column('background_id', sa.Integer(), nullable=True))
        batch_op.drop_column('background_description')
        batch_op.create_foreign_key(
            'fk_session_character_current_background',
            'session_character_background',
            ['id', 'background_id'],
            ['session_character_id', 'id'],
            ondelete='NO ACTION',
            deferrable=True,
            initially='DEFERRED',
        )

    for char_id, bg_id in session_char_bg_map.items():
        connection.execute(
            sa.text(
                'UPDATE session_character '
                'SET background_id = :bg_id '
                'WHERE id = :char_id'
            ),
            {'bg_id': bg_id, 'char_id': char_id},
        )

    with op.batch_alter_table('session_dialogue', schema=None, recreate='always') as batch_op:
        batch_op.add_column(sa.Column('speaker_background_id', sa.Integer(), nullable=True))

    for char_id, bg_id in session_char_bg_map.items():
        connection.execute(
            sa.text(
                "UPDATE session_dialogue "
                "SET speaker_background_id = :bg_id "
                "WHERE speaker_id = :char_id AND kind = 'Dialogue'"
            ),
            {'bg_id': bg_id, 'char_id': char_id},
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


def downgrade() -> None:
    """Downgrade schema."""
    connection = op.get_bind()

    template_char_bg_map: dict[int, str] = {}
    template_char_rows = connection.execute(
        sa.text(
            'SELECT tc.id AS id, tcb.background AS background '
            'FROM template_character tc '
            'LEFT JOIN template_character_background tcb '
            '  ON tc.initial_background_id = tcb.id '
            'ORDER BY tc.id'
        )
    ).fetchall()
    for row in template_char_rows:
        template_char_bg_map[row.id] = row.background or ''

    session_char_bg_map: dict[int, str] = {}
    session_char_rows = connection.execute(
        sa.text(
            'SELECT sc.id AS id, scb.background AS background '
            'FROM session_character sc '
            'LEFT JOIN session_character_background scb '
            '  ON sc.background_id = scb.id '
            'ORDER BY sc.id'
        )
    ).fetchall()
    for row in session_char_rows:
        session_char_bg_map[row.id] = row.background or ''

    with op.batch_alter_table('session_dialogue', schema=None, recreate='always') as batch_op:
        batch_op.drop_constraint('fk_session_dialogue_speaker_background_owner', type_='foreignkey')
        batch_op.drop_constraint('fk_session_dialogue_speaker_background_id', type_='foreignkey')
        batch_op.drop_constraint('ck_session_dialogue_speaker_background', type_='check')
        batch_op.drop_column('speaker_background_id')

    with op.batch_alter_table('session_character', schema=None, recreate='always') as batch_op:
        batch_op.add_column(
            sa.Column('background_description', sa.Text(), nullable=False, server_default='')
        )
        batch_op.drop_constraint('fk_session_character_current_background', type_='foreignkey')
        batch_op.drop_column('background_id')

    for char_id, bg_text in session_char_bg_map.items():
        connection.execute(
            sa.text(
                'UPDATE session_character '
                'SET background_description = :background_description '
                'WHERE id = :char_id'
            ),
            {'background_description': bg_text, 'char_id': char_id},
        )

    with op.batch_alter_table('session_character', schema=None, recreate='always') as batch_op:
        batch_op.alter_column(
            'background_description',
            existing_type=sa.Text(),
            nullable=False,
            server_default=None,
        )

    with op.batch_alter_table('template_character', schema=None, recreate='always') as batch_op:
        batch_op.add_column(
            sa.Column('background_description', sa.Text(), nullable=False, server_default='')
        )
        batch_op.drop_constraint('fk_template_character_initial_background', type_='foreignkey')
        batch_op.drop_column('initial_background_id')

    for char_id, bg_text in template_char_bg_map.items():
        connection.execute(
            sa.text(
                'UPDATE template_character '
                'SET background_description = :background_description '
                'WHERE id = :char_id'
            ),
            {'background_description': bg_text, 'char_id': char_id},
        )

    with op.batch_alter_table('template_character', schema=None, recreate='always') as batch_op:
        batch_op.alter_column(
            'background_description',
            existing_type=sa.Text(),
            nullable=False,
            server_default=None,
        )

    op.drop_table('session_character_background_transition')
    op.drop_table('session_character_background')
    op.drop_table('template_character_background_transition')
    op.drop_table('template_character_background')
