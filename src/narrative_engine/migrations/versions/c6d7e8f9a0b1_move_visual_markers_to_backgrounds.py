"""add background names and move visual marker lists to backgrounds

Revision ID: c6d7e8f9a0b1
Revises: a4b5c6d7e8f9
Create Date: 2026-12-22 15:30:00.000000

"""
from collections import defaultdict
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c6d7e8f9a0b1'
down_revision: Union[str, Sequence[str], None] = 'a4b5c6d7e8f9'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

MAX_BACKGROUND_NAME_LENGTH = 100


def _assign_unique_names(rows: Sequence[sa.Row]) -> list[tuple[int, int, str]]:
    """Assign deterministic per-owner unique background names for existing rows."""
    by_owner: dict[int, list[int]] = defaultdict(list)
    for row in rows:
        by_owner[int(row.owner_id)].append(int(row.id))

    assigned: list[tuple[int, int, str]] = []
    for owner_id, bg_ids in by_owner.items():
        if len(bg_ids) == 1:
            assigned.append((bg_ids[0], owner_id, 'default'))
        else:
            for bg_id in bg_ids:
                assigned.append((bg_id, owner_id, f'background_{bg_id}'))
    return assigned


def _upgrade_background_table(
    connection: sa.Connection,
    *,
    bg_table: str,
    owner_table: str,
    owner_fk_col: str,
    marker_col: str,
    uq_name: str,
    ck_name: str,
) -> None:
    """Move a JSON visual-marker column from ``owner_table`` into ``bg_table`` and add ``name``."""
    owner_markers = {
        int(row.id): (row.markers if row.markers is not None else '[]')
        for row in connection.execute(
            sa.text(f'SELECT id, {marker_col} AS markers FROM {owner_table} ORDER BY id')
        ).fetchall()
    }
    bg_rows = connection.execute(
        sa.text(
            f'SELECT id, {owner_fk_col} AS owner_id FROM {bg_table} ORDER BY id'
        )
    ).fetchall()
    assignments = _assign_unique_names(bg_rows)

    with op.batch_alter_table(bg_table, schema=None, recreate='always') as batch_op:
        batch_op.add_column(
            sa.Column('name', sa.String(length=MAX_BACKGROUND_NAME_LENGTH), nullable=True)
        )
        batch_op.add_column(
            sa.Column(marker_col, sa.JSON(), nullable=False, server_default='[]')
        )

    for bg_id, owner_id, bg_name in assignments:
        connection.execute(
            sa.text(
                f'UPDATE {bg_table} '
                f'SET name = :name, {marker_col} = :markers '
                f'WHERE id = :bg_id'
            ),
            {
                'name': bg_name,
                'markers': owner_markers.get(owner_id, '[]'),
                'bg_id': bg_id,
            },
        )

    with op.batch_alter_table(bg_table, schema=None, recreate='always') as batch_op:
        batch_op.alter_column(
            'name',
            existing_type=sa.String(length=MAX_BACKGROUND_NAME_LENGTH),
            nullable=False,
        )
        batch_op.create_unique_constraint(uq_name, [owner_fk_col, 'name'])
        batch_op.create_check_constraint(
            ck_name,
            f'length(name) >= 1 AND length(name) <= {MAX_BACKGROUND_NAME_LENGTH}',
        )

    with op.batch_alter_table(owner_table, schema=None, recreate='always') as batch_op:
        batch_op.drop_column(marker_col)


def _downgrade_background_table(
    connection: sa.Connection,
    *,
    bg_table: str,
    owner_table: str,
    owner_active_bg_col: str,
    marker_col: str,
    uq_name: str,
    ck_name: str,
) -> None:
    """Restore a JSON visual-marker column onto ``owner_table`` and drop ``name``/markers from ``bg_table``."""
    owner_markers = {
        int(row.id): (row.markers if row.markers is not None else '[]')
        for row in connection.execute(
            sa.text(
                f'SELECT o.id AS id, b.{marker_col} AS markers '
                f'FROM {owner_table} o '
                f'LEFT JOIN {bg_table} b ON o.{owner_active_bg_col} = b.id '
                f'ORDER BY o.id'
            )
        ).fetchall()
    }

    with op.batch_alter_table(owner_table, schema=None, recreate='always') as batch_op:
        batch_op.add_column(
            sa.Column(marker_col, sa.JSON(), nullable=False, server_default='[]')
        )

    for owner_id, markers in owner_markers.items():
        connection.execute(
            sa.text(
                f'UPDATE {owner_table} '
                f'SET {marker_col} = :markers '
                f'WHERE id = :owner_id'
            ),
            {'markers': markers, 'owner_id': owner_id},
        )

    with op.batch_alter_table(bg_table, schema=None, recreate='always') as batch_op:
        batch_op.drop_constraint(uq_name, type_='unique')
        batch_op.drop_constraint(ck_name, type_='check')
        batch_op.drop_column(marker_col)
        batch_op.drop_column('name')


def upgrade() -> None:
    """Upgrade schema."""
    connection = op.get_bind()

    _upgrade_background_table(
        connection,
        bg_table='template_narrative_background',
        owner_table='template_narrative',
        owner_fk_col='template_narrative_id',
        marker_col='available_backdrops',
        uq_name='uq_template_narrative_background_owner_name',
        ck_name='ck_template_narrative_background_name_length',
    )
    _upgrade_background_table(
        connection,
        bg_table='session_narrative_background',
        owner_table='session_narrative',
        owner_fk_col='session_narrative_id',
        marker_col='available_backdrops',
        uq_name='uq_session_narrative_background_owner_name',
        ck_name='ck_session_narrative_background_name_length',
    )
    _upgrade_background_table(
        connection,
        bg_table='template_character_background',
        owner_table='template_character',
        owner_fk_col='template_character_id',
        marker_col='available_emotions',
        uq_name='uq_template_character_background_owner_name',
        ck_name='ck_template_character_background_name_length',
    )
    _upgrade_background_table(
        connection,
        bg_table='session_character_background',
        owner_table='session_character',
        owner_fk_col='session_character_id',
        marker_col='available_emotions',
        uq_name='uq_session_character_background_owner_name',
        ck_name='ck_session_character_background_name_length',
    )


def downgrade() -> None:
    """Downgrade schema."""
    connection = op.get_bind()

    _downgrade_background_table(
        connection,
        bg_table='session_character_background',
        owner_table='session_character',
        owner_active_bg_col='background_id',
        marker_col='available_emotions',
        uq_name='uq_session_character_background_owner_name',
        ck_name='ck_session_character_background_name_length',
    )
    _downgrade_background_table(
        connection,
        bg_table='template_character_background',
        owner_table='template_character',
        owner_active_bg_col='initial_background_id',
        marker_col='available_emotions',
        uq_name='uq_template_character_background_owner_name',
        ck_name='ck_template_character_background_name_length',
    )
    _downgrade_background_table(
        connection,
        bg_table='session_narrative_background',
        owner_table='session_narrative',
        owner_active_bg_col='background_id',
        marker_col='available_backdrops',
        uq_name='uq_session_narrative_background_owner_name',
        ck_name='ck_session_narrative_background_name_length',
    )
    _downgrade_background_table(
        connection,
        bg_table='template_narrative_background',
        owner_table='template_narrative',
        owner_active_bg_col='initial_background_id',
        marker_col='available_backdrops',
        uq_name='uq_template_narrative_background_owner_name',
        ck_name='ck_template_narrative_background_name_length',
    )
