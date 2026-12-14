"""add user_note to session_narrative

Revision ID: b4c9d2e3f5a6
Revises: a3b8c9d1e2f4
Create Date: 2026-12-09 21:10:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b4c9d2e3f5a6'
down_revision: Union[str, Sequence[str], None] = 'a3b8c9d1e2f4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table('session_narrative', schema=None) as batch_op:
        batch_op.add_column(sa.Column('user_note', sa.Text(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('session_narrative', schema=None) as batch_op:
        batch_op.drop_column('user_note')
