"""Create the core application tables."""

import sqlalchemy as sa
from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "threads",
        sa.Column("thread_id", sa.String(), primary_key=True),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("first_at", sa.DateTime(), nullable=False),
        sa.Column("last_at", sa.DateTime(), nullable=False),
        sa.Column("n_complaints", sa.Integer(), nullable=False),
        sa.CheckConstraint("kind IN ('duplicate', 'repeat')", name="ck_threads_kind"),
        sa.CheckConstraint("n_complaints >= 0", name="ck_threads_n_complaints"),
    )
    op.create_table(
        "complaints",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("district", sa.String(), nullable=False),
        sa.Column("block", sa.String(), nullable=False),
        sa.Column("ward_cell", sa.String(), nullable=False),
        sa.Column("dept", sa.String(), nullable=False),
        sa.Column("service", sa.String(), nullable=False),
        sa.Column("issue_type", sa.String(), nullable=False),
        sa.Column("channel", sa.String(), nullable=False),
        sa.Column("lang_style", sa.String(), nullable=False),
        sa.Column("text_redacted", sa.Text(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("closed_at", sa.DateTime()),
        sa.Column("closure_remark_redacted", sa.Text()),
        sa.Column(
            "reopened_flag",
            sa.Boolean(create_constraint=True, name="ck_complaints_reopened_flag"),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column("reopen_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("transfer_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("thread_id", sa.String(), sa.ForeignKey("threads.thread_id")),
        sa.CheckConstraint("reopen_count >= 0", name="ck_complaints_reopen_count"),
        sa.CheckConstraint("transfer_count >= 0", name="ck_complaints_transfer_count"),
    )
    op.create_table(
        "hotspots",
        sa.Column("hotspot_id", sa.String(), primary_key=True),
        sa.Column("service", sa.String(), nullable=False),
        sa.Column("location_key", sa.String(), nullable=False),
        sa.Column("period", sa.String(), nullable=False),
        sa.Column("repeat_count", sa.Integer(), nullable=False),
        sa.Column("repeat_rate", sa.Float(), nullable=False),
        sa.Column("severity", sa.Float(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.CheckConstraint("repeat_count >= 0", name="ck_hotspots_repeat_count"),
        sa.CheckConstraint("repeat_rate BETWEEN 0 AND 1", name="ck_hotspots_repeat_rate"),
    )
    op.create_table(
        "cause_findings",
        sa.Column("finding_id", sa.String(), primary_key=True),
        sa.Column("hotspot_id", sa.String(), sa.ForeignKey("hotspots.hotspot_id"), nullable=False),
        sa.Column("cause_code", sa.String(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("evidence_json", sa.JSON(), nullable=False),
        sa.Column("generated_at", sa.DateTime(), nullable=False),
        sa.Column("model_version", sa.String(), nullable=False),
        sa.CheckConstraint("confidence BETWEEN 0 AND 1", name="ck_findings_confidence"),
    )
    op.create_table(
        "interventions_library",
        sa.Column("code", sa.String(), primary_key=True),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("cause_codes", sa.JSON(), nullable=False),
        sa.Column("owner_role", sa.String(), nullable=False),
        sa.Column("effort", sa.String(), nullable=False),
        sa.Column("standard_ref_note", sa.Text(), nullable=False),
    )
    op.create_table(
        "users",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("district_scope", sa.String()),
        sa.Column("dept_scope", sa.String()),
    )
    op.create_table(
        "recommendations",
        sa.Column("rec_id", sa.String(), primary_key=True),
        sa.Column(
            "finding_id", sa.String(), sa.ForeignKey("cause_findings.finding_id"), nullable=False
        ),
        sa.Column(
            "intervention_code",
            sa.String(),
            sa.ForeignKey("interventions_library.code"),
            nullable=False,
        ),
        sa.Column("rank_score", sa.Float(), nullable=False),
        sa.Column("status", sa.String(), nullable=False, server_default="proposed"),
        sa.Column("decided_by", sa.String(), sa.ForeignKey("users.id")),
        sa.Column("decided_at", sa.DateTime()),
        sa.Column("reason", sa.Text()),
        sa.CheckConstraint(
            "status IN ('proposed', 'accepted', 'modified', 'rejected')",
            name="ck_recommendations_status",
        ),
    )
    op.create_table(
        "actions",
        sa.Column("action_id", sa.String(), primary_key=True),
        sa.Column("rec_id", sa.String(), sa.ForeignKey("recommendations.rec_id"), nullable=False),
        sa.Column("started_at", sa.DateTime()),
        sa.Column("due_at", sa.DateTime(), nullable=False),
        sa.Column("closed_at", sa.DateTime()),
        sa.Column("status", sa.String(), nullable=False),
    )
    op.create_table(
        "impact_results",
        sa.Column("action_id", sa.String(), sa.ForeignKey("actions.action_id"), primary_key=True),
        sa.Column("pre_rate", sa.Float()),
        sa.Column("post_rate", sa.Float()),
        sa.Column("control_pre", sa.Float()),
        sa.Column("control_post", sa.Float()),
        sa.Column("did_estimate", sa.Float()),
        sa.Column("ci_low", sa.Float()),
        sa.Column("ci_high", sa.Float()),
        sa.Column("computed_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint("pre_rate BETWEEN 0 AND 1", name="ck_impact_pre_rate"),
        sa.CheckConstraint("post_rate BETWEEN 0 AND 1", name="ck_impact_post_rate"),
        sa.CheckConstraint("control_pre BETWEEN 0 AND 1", name="ck_impact_control_pre"),
        sa.CheckConstraint("control_post BETWEEN 0 AND 1", name="ck_impact_control_post"),
    )
    op.create_table(
        "audit_log",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("ts", sa.DateTime(), nullable=False),
        sa.Column("user_id", sa.String(), sa.ForeignKey("users.id")),
        sa.Column("event", sa.String(), nullable=False),
        sa.Column("object_ref", sa.String(), nullable=False),
        sa.Column("payload_json", sa.JSON(), nullable=False),
        sa.Column("prev_hash", sa.String()),
        sa.Column("hash", sa.String(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("audit_log")
    op.drop_table("impact_results")
    op.drop_table("actions")
    op.drop_table("recommendations")
    op.drop_table("users")
    op.drop_table("interventions_library")
    op.drop_table("cause_findings")
    op.drop_table("hotspots")
    op.drop_table("complaints")
    op.drop_table("threads")
