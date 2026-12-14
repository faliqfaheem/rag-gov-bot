from collect import clean_html, lexical_to_text


FAQ_PAGE = """
<html><head><title>Ignored | Site</title></head><body>
<nav>Home Menu</nav>
<a>Skip to content</a>
<main>
  <details><summary>1. How do I renew my MyKad?</summary>
    <p>Visit any JPN branch.</p><p>Bring your old card.</p></details>
  <details><summary>Is there a fee?</summary><p>RM10.</p></details>
</main>
<footer>Copyright</footer></body></html>
"""


def test_faq_accordions_become_question_answer_pairs():
    title, body = clean_html(FAQ_PAGE, "MyKad renewal")
    assert title == "MyKad renewal"
    assert body == (
        "Q: How do I renew my MyKad?\nA: Visit any JPN branch.\nBring your old card.\n\n"
        "Q: Is there a fee?\nA: RM10."
    )


def test_plain_page_drops_navigation_and_skip_links():
    html = "<body><nav>Menu</nav><main><a>Skip to content</a><p>Online filing via MyTax.</p></main></body>"
    _, body = clean_html(html, "e-Filing")
    assert body == "Online filing via MyTax."


def test_tables_keep_each_row_on_one_line():
    html = """<main><table>
      <tr><th>Chargeable income (RM)</th><th>Rate %</th></tr>
      <tr><td>0 - 5,000</td><td>0</td></tr>
      <tr><td>5,001 - 20,000</td><td>1</td></tr>
    </table></main>"""
    _, body = clean_html(html, "Tax rates")
    assert body == "Chargeable income (RM) | Rate %\n0 - 5,000 | 0\n5,001 - 20,000 | 1"


def test_mygov_rich_text_becomes_plain_text():
    body = {"root": {"children": [
        {"type": "paragraph", "children": [{"type": "text", "text": "Ways to renew:"}]},
        {"type": "list", "children": [
            {"type": "listitem", "children": [{"type": "text", "text": "MyJPJ app"}]},
            {"type": "listitem", "children": [{"type": "text", "text": "JPJ counter"}]},
        ]},
        {"type": "block", "fields": {"id": "68c0e429dff2ee8e5bd61ead", "blockType": "accordion",
            "blockName": "", "title": "Eligibility",
            "body": {"root": {"children": [
                {"type": "paragraph", "children": [{"type": "text", "text": "16 years old and above"}]}]}}}},
        {"type": "block", "fields": {"blockType": "button", "buttonStyle": "default", "blockName": ""}},
    ]}}
    text = lexical_to_text(body).strip()
    assert text == "Ways to renew:\n\n- MyJPJ app\n- JPJ counter\n\nEligibility\n16 years old and above"


def test_mygov_read_more_link_lines_are_dropped():
    body = {"root": {"children": [
        {"type": "paragraph", "children": [{"type": "text", "text": "CDL: 1-5 years"}]},
        {"type": "paragraph", "children": [{"type": "text", "text": "Reference: Read more"}]},
        {"type": "paragraph", "children": [{"type": "text", "text": "Rujukan: Read more"}]},
    ]}}
    assert lexical_to_text(body).strip() == "CDL: 1-5 years"
