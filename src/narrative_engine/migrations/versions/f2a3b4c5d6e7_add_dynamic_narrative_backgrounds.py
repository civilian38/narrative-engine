"""add dynamic narrative backgrounds and transitions

Revision ID: f2a3b4c5d6e7
Revises: e1f2a3b4c5d6
Create Date: 2026-12-21 22:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'f2a3b4c5d6e7'
down_revision: Union[str, Sequence[str], None] = 'e1f2a3b4c5d6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

MAX_WORLD_BACKGROUND_LENGTH = 1000
MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH = 500


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'template_narrative_background',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('background', sa.String(length=MAX_WORLD_BACKGROUND_LENGTH), nullable=False),
        sa.Column('template_narrative_id', sa.Integer(), nullable=False),
        sa.CheckConstraint(
            f'length(background) <= {MAX_WORLD_BACKGROUND_LENGTH}',
            name='ck_template_narrative_background_length',
        ),
        sa.ForeignKeyConstraint(
            ['template_narrative_id'],
            ['template_narrative.id'],
            ondelete='CASCADE',
        ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'template_narrative_id',
            'id',
            name='uq_template_narrative_background_owner_id',
        ),
    )

    op.create_table(
        'template_narrative_background_transition',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('template_narrative_id', sa.Integer(), nullable=False),
        sa.Column('from_background_id', sa.Integer(), nullable=False),
        sa.Column('to_background_id', sa.Integer(), nullable=False),
        sa.Column(
            'condition',
            sa.String(length=MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH),
            nullable=False,
        ),
        sa.CheckConstraint(
            'from_background_id != to_background_id',
            name='ck_template_narrative_bg_transition_no_self',
        ),
        sa.CheckConstraint(
            f'length(condition) <= {MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH}',
            name='ck_template_narrative_bg_transition_condition_length',
        ),
        sa.ForeignKeyConstraint(
            ['template_narrative_id'],
            ['template_narrative.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['from_background_id'],
            ['template_narrative_background.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['to_background_id'],
            ['template_narrative_background.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['template_narrative_id', 'from_background_id'],
            [
                'template_narrative_background.template_narrative_id',
                'template_narrative_background.id',
            ],
            ondelete='CASCADE',
            name='fk_template_bg_transition_from_owner',
        ),
        sa.ForeignKeyConstraint(
            ['template_narrative_id', 'to_background_id'],
            [
                'template_narrative_background.template_narrative_id',
                'template_narrative_background.id',
            ],
            ondelete='CASCADE',
            name='fk_template_bg_transition_to_owner',
        ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'from_background_id',
            'to_background_id',
            name='uq_template_narrative_bg_transition_pair',
        ),
    )

    op.create_table(
        'session_narrative_background',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('background', sa.String(length=MAX_WORLD_BACKGROUND_LENGTH), nullable=False),
        sa.Column('session_narrative_id', sa.Integer(), nullable=False),
        sa.CheckConstraint(
            f'length(background) <= {MAX_WORLD_BACKGROUND_LENGTH}',
            name='ck_session_narrative_background_length',
        ),
        sa.ForeignKeyConstraint(
            ['session_narrative_id'],
            ['session_narrative.id'],
            ondelete='CASCADE',
        ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'session_narrative_id',
            'id',
            name='uq_session_narrative_background_owner_id',
        ),
    )

    op.create_table(
        'session_narrative_background_transition',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('session_narrative_id', sa.Integer(), nullable=False),
        sa.Column('from_background_id', sa.Integer(), nullable=False),
        sa.Column('to_background_id', sa.Integer(), nullable=False),
        sa.Column(
            'condition',
            sa.String(length=MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH),
            nullable=False,
        ),
        sa.CheckConstraint(
            'from_background_id != to_background_id',
            name='ck_session_narrative_bg_transition_no_self',
        ),
        sa.CheckConstraint(
            f'length(condition) <= {MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH}',
            name='ck_session_narrative_bg_transition_condition_length',
        ),
        sa.ForeignKeyConstraint(
            ['session_narrative_id'],
            ['session_narrative.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['from_background_id'],
            ['session_narrative_background.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['to_background_id'],
            ['session_narrative_background.id'],
            ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['session_narrative_id', 'from_background_id'],
            [
                'session_narrative_background.session_narrative_id',
                'session_narrative_background.id',
            ],
            ondelete='CASCADE',
            name='fk_session_bg_transition_from_owner',
        ),
        sa.ForeignKeyConstraint(
            ['session_narrative_id', 'to_background_id'],
            [
                'session_narrative_background.session_narrative_id',
                'session_narrative_background.id',
            ],
            ondelete='CASCADE',
            name='fk_session_bg_transition_to_owner',
        ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'from_background_id',
            'to_background_id',
            name='uq_session_narrative_bg_transition_pair',
        ),
    )

    connection = op.get_bind()

    template_rows = connection.execute(
        sa.text('SELECT id, world_description FROM template_narrative ORDER BY id')
    ).fetchall()
    template_bg_map: dict[int, int] = {}
    for row in template_rows:
        bg_text = (row.world_description or '')[:MAX_WORLD_BACKGROUND_LENGTH]
        result = connection.execute(
            sa.text(
                'INSERT INTO template_narrative_background '
                '(background, template_narrative_id) '
                'VALUES (:background, :template_narrative_id)'
            ),
            {'background': bg_text, 'template_narrative_id': row.id},
        )
        template_bg_map[row.id] = int(result.lastrowid)

    session_rows = connection.execute(
        sa.text('SELECT id, world_description FROM session_narrative ORDER BY id')
    ).fetchall()
    session_bg_map: dict[int, int] = {}
    for row in session_rows:
        bg_text = (row.world_description or '')[:MAX_WORLD_BACKGROUND_LENGTH]
        result = connection.execute(
            sa.text(
                'INSERT INTO session_narrative_background '
                '(background, session_narrative_id) '
                'VALUES (:background, :session_narrative_id)'
            ),
            {'background': bg_text, 'session_narrative_id': row.id},
        )
        session_bg_map[row.id] = int(result.lastrowid)

    with op.batch_alter_table('template_narrative', schema=None, recreate='always') as batch_op:
        batch_op.add_column(sa.Column('initial_background_id', sa.Integer(), nullable=True))
        batch_op.drop_column('world_description')
        batch_op.create_foreign_key(
            'fk_template_narrative_initial_background',
            'template_narrative_background',
            ['id', 'initial_background_id'],
            ['template_narrative_id', 'id'],
            ondelete='NO ACTION',
            deferrable=True,
            initially='DEFERRED',
        )

    for template_id, bg_id in template_bg_map.items():
        connection.execute(
            sa.text(
                'UPDATE template_narrative '
                'SET initial_background_id = :bg_id '
                'WHERE id = :template_id'
            ),
            {'bg_id': bg_id, 'template_id': template_id},
        )

    with op.batch_alter_table('session_narrative', schema=None, recreate='always') as batch_op:
        batch_op.add_column(sa.Column('background_id', sa.Integer(), nullable=True))
        batch_op.drop_column('world_description')
        batch_op.create_foreign_key(
            'fk_session_narrative_current_background',
            'session_narrative_background',
            ['id', 'background_id'],
            ['session_narrative_id', 'id'],
            ondelete='NO ACTION',
            deferrable=True,
            initially='DEFERRED',
        )

    for session_id, bg_id in session_bg_map.items():
        connection.execute(
            sa.text(
                'UPDATE session_narrative '
                'SET background_id = :bg_id '
                'WHERE id = :session_id'
            ),
            {'bg_id': bg_id, 'session_id': session_id},
        )

    with op.batch_alter_table('session_turn', schema=None, recreate='always') as batch_op:
        batch_op.add_column(sa.Column('background_id', sa.Integer(), nullable=True))

    for session_id, bg_id in session_bg_map.items():
        connection.execute(
            sa.text(
                'UPDATE session_turn '
                'SET background_id = :bg_id '
                'WHERE session_narrative_id = :session_id'
            ),
            {'bg_id': bg_id, 'session_id': session_id},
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


def downgrade() -> None:
    """Downgrade schema."""
    connection = op.get_bind()

    template_world_map: dict[int, str] = {}
    template_rows = connection.execute(
        sa.text(
            'SELECT tn.id AS id, tnb.background AS background '
            'FROM template_narrative tn '
            'LEFT JOIN template_narrative_background tnb '
            '  ON tn.initial_background_id = tnb.id '
            'ORDER BY tn.id'
        )
    ).fetchall()
    for row in template_rows:
        template_world_map[row.id] = row.background or ''

    session_world_map: dict[int, str] = {}
    session_rows = connection.execute(
        sa.text(
            'SELECT sn.id AS id, snb.background AS background '
            'FROM session_narrative sn '
            'LEFT JOIN session_narrative_background snb '
            '  ON sn.background_id = snb.id '
            'ORDER BY sn.id'
        )
    ).fetchall()
    for row in session_rows:
        session_world_map[row.id] = row.background or ''

    with op.batch_alter_table('session_turn', schema=None, recreate='always') as batch_op:
        batch_op.drop_constraint('fk_session_turn_background_session', type_='foreignkey')
        batch_op.drop_constraint('fk_session_turn_background_id', type_='foreignkey')
        batch_op.drop_column('background_id')

    with op.batch_alter_table('session_narrative', schema=None, recreate='always') as batch_op:
        batch_op.add_column(
            sa.Column('world_description', sa.Text(), nullable=False, server_default='')
        )
        batch_op.drop_constraint('fk_session_narrative_current_background', type_='foreignkey')
        batch_op.drop_column('background_id')

    for session_id, world_description in session_world_map.items():
        connection.execute(
            sa.text(
                'UPDATE session_narrative '
                'SET world_description = :world_description '
                'WHERE id = :session_id'
            ),
            {'world_description': world_description, 'session_id': session_id},
        )

    with op.batch_alter_table('session_narrative', schema=None, recreate='always') as batch_op:
        batch_op.alter_column(
            'world_description',
            existing_type=sa.Text(),
            nullable=False,
            server_default=None,
        )

    with op.batch_alter_table('template_narrative', schema=None, recreate='always') as batch_op:
        batch_op.add_column(
            sa.Column('world_description', sa.Text(), nullable=False, server_default='')
        )
        batch_op.drop_constraint('fk_template_narrative_initial_background', type_='foreignkey')
        batch_op.drop_column('initial_background_id')

    for template_id, world_description in template_world_map.items():
        connection.execute(
            sa.text(
                'UPDATE template_narrative '
                'SET world_description = :world_description '
                'WHERE id = :template_id'
            ),
            {'world_description': world_description, 'template_id': template_id},
        )

    with op.batch_alter_table('template_narrative', schema=None, recreate='always') as batch_op:
        batch_op.alter_column(
            'world_description',
            existing_type=sa.Text(),
            nullable=False,
            server_default=None,
        )

    op.drop_table('session_narrative_background_transition')
    op.drop_table('session_narrative_background')
    op.drop_table('template_narrative_background_transition')
    op.drop_table('template_narrative_background')
