"""Prompt construction for the translate → validate → synthesise loop.

The three user prompts carry explicit ``TASK:`` markers so scripted
translators (the offline test fakes, the ``APRN_AGENT_CQL`` canned
mode) can dispatch on them the same way a real model reads them.
"""

from __future__ import annotations

# The grammar exactly as documented in docs/CQL_USAGE.md, "Grammar
# (EBNF)".  Keep the two in sync when the grammar evolves.
CQL_GRAMMAR = """\
statement     = select | predict | pathfind | nearest | mapper | search
              | homology | consistency | community | "STATS"
              | "HELP" | "DESCRIBE"
              | match | export | load | link | unlink | delete
              | insert | update
              | snapshot_export | subgraph | layout_cmd
select        = "SELECT" select_list "FROM" source
              ["WHERE" condition] ["GROUP" "BY" field]
              ["LIMIT" integer ["OFFSET" integer]]
select_list   = "*" | target_word | item {"," item}
item          = aggregate | field
aggregate     = ("COUNT" | "AVG" | "SUM" | "MIN" | "MAX")
                "(" ("*" | field) ")"
target_word   = "nodes" | "edges" | "clusters"
source        = "graph" | "nodes" | "edges" | "clusters"
predict       = "PREDICT" {named_arg}
pathfind      = "PATHFIND" integer "TO" integer {named_arg}
nearest       = "NEAREST" integer {named_arg}
mapper        = "MAPPER" {named_arg}
search        = "SEARCH" string {named_arg}
              ["FILTER" "IN" "community" "[" integer "]"]
homology      = "HOMOLOGY" {named_arg}
consistency   = "CONSISTENCY" {named_arg}
community     = "COMMUNITY" {named_arg}
match        = "MATCH" "(" identifier ")" edge "(" identifier ")"
              ["WHERE" condition] ["LIMIT" integer]
edge         = ("->" | "-") "[" identifier [":" identifier] "]" ("->" | "-")
export      = "EXPORT" select "INTO" string ["FORMAT" ("csv" | "json")]
snapshot_export = "EXPORT" "SNAPSHOT" ["INTO" string] {named_arg}
subgraph    = "SUBGRAPH" integer {named_arg}
layout_cmd  = "LAYOUT" {named_arg}
load        = "LOAD" string ["AS" identifier] ["MAPPING" string] ["DIM" integer]
link        = "LINK" integer integer ["WEIGHT" float] ["TYPE" identifier]
unlink      = "UNLINK" integer integer
delete      = "DELETE" integer
insert      = "INSERT" "NODE" string ["VECTOR" "[" float {"," float} "]"] ["METADATA" string]
update      = "UPDATE" integer "SET" ("METADATA" | "TAG" | "NOTE") string
describe      = "DESCRIBE"
named_arg     = (identifier | keyword) "=" value
condition     = conjunction {"OR" conjunction}
conjunction   = unary {"AND" unary}
unary         = ["NOT"] primary
primary       = field op value | identifier "(" [value {"," value}] ")"
              | "(" condition ")"
field         = identifier {"." identifier}
              | "metadata" "[" string "]"
              | "metadata" "." identifier
op            = "=" | "!=" | "<" | ">" | "<=" | ">=" | "<>" | "CONTAINS"
value         = integer | float | string | identifier"""

# Examples the model can pattern-match against; the reading ones run
# against a freshly ingested arena as-is, the mutating ones (LINK,
# UPDATE) additionally need a --write session.
CQL_EXAMPLES = """\
SELECT * FROM nodes WHERE degree >= 3
SELECT COUNT(*) FROM nodes
SELECT * FROM edges WHERE type = "Manual"
NEAREST 0 k=5
SELECT * FROM nodes WHERE text CONTAINS "ice"
STATS
MATCH (n)-[r]->(m) LIMIT 5
EXPORT SELECT * FROM edges INTO "edges.csv"
LINK 3 7 WEIGHT 0.5 TYPE Hallucinated
UPDATE 4 SET NOTE "check citations\""""

SYSTEM_MESSAGE = """\
You are the Apeiron query agent. You perform two tasks.

Task "Translate": given a natural-language question about a knowledge
arena plus the arena's schema, respond with EXACTLY ONE CQL
(Categorical Query Language) statement that retrieves the answer. No
prose, no markdown, no code fences, no explanation — the raw
statement only.

Task "Answer": given the question and the CQL result text, respond
with a short, plain answer in the language of the question. Quote the
numbers you found. Do not mention CQL.

Each user prompt carries the grammar, worked examples and the arena
schema inline; read them, they are the ground truth."""

_RULES = """\
Rules:
- Keywords are case-insensitive; quote string values.
- Exactly one statement per reply; the executor runs one statement
  per call and keeps no state between calls.
- Node ids are 0-based positions among the live entities."""


def _grammar_block() -> str:
    return ("CQL grammar (EBNF):\n\n```ebnf\n" + CQL_GRAMMAR
            + "\n```\n\nValid examples:\n\n```\n" + CQL_EXAMPLES
            + "\n```\n")


def translation_prompt(schema_text: str, question: str) -> str:
    """First-round prompt: grammar + examples + schema + question."""
    return f"""\
TASK: Translate — respond with EXACTLY ONE CQL statement.

{_grammar_block()}
{schema_text}

{_RULES}

Question: {question}"""


def retry_prompt(schema_text: str, question: str, cql: str,
                error: str) -> str:
    """Validator-loop prompt: the rejected statement + the executor error."""
    return f"""\
TASK: Translate — respond with EXACTLY ONE CQL statement.

{_grammar_block()}
{schema_text}

{_RULES}

Question: {question}

Your previous attempt was:

{cql}

The executor rejected it with EXACTLY this error:

{error}

Fix the statement and respond with EXACTLY ONE corrected CQL statement,
no prose."""


def synthesis_prompt(question: str, result_text: str,
                    node_texts=None) -> str:
    """Final prompt: question + result → a short plain answer.

    ``node_texts`` (when the result is a node table) carries the
    blob text of the listed nodes, per the spec's synthesis step.
    """
    text_section = ""
    if node_texts:
        text_section = ("\nText of the nodes listed above:\n"
                        + "\n".join(f"- {t}" for t in node_texts)
                        + "\n")
    return f"""\
TASK: Answer — respond with a short plain-language answer.

Question: {question}

CQL result:

{result_text}{text_section}"""
