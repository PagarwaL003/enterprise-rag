from pathlib import Path

from enterprise_rag.ingestion.loader import clean_markdown, url_for
from enterprise_rag.security.access import AccessPolicy

BASE = "https://handbook.gitlab.com/handbook/"
POLICY = Path(__file__).resolve().parents[1] / "config" / "access_policy.yaml"


def test_clean_markdown_strips_hugo_shortcodes_links_and_html():
    raw = ('{{% alert title="Note" color="info" %}}Read the [expense policy](/handbook/finance/).{{% /alert %}}\n'
           '<!-- hidden --><details>More</details>\n\n\n\nEnd {{< label name="Visibility: Audit" >}}')
    out = clean_markdown(raw)
    assert out == "Read the expense policy.\nMore\n\nEnd"


def test_url_for_index_and_regular_pages():
    assert url_for("finance/_index.md", BASE) == BASE + "finance/"
    assert url_for("finance/expenses.md", BASE) == BASE + "finance/expenses/"
    assert url_for("_index.md", BASE) == BASE


def test_policy_acls_and_tokens():
    policy = AccessPolicy(POLICY)
    assert "all-employees" in policy.acl_for("people-group")
    assert "all-employees" not in policy.acl_for("finance")
    assert policy.acl_for("unknown-dept") == policy.default_groups
    assert policy.user_for_token("demo-bob-token").name == "bob"
    assert policy.user_for_token("wrong") is None
    assert policy.user_for_token("") is None
