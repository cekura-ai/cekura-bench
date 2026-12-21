# Agent definitions

The agent under test, grouped by the benchmark that uses it. Each definition directory holds a
`system-prompt.txt`, a `first-message.txt` and a `tool-definitions.json`; the ones that are scored on tool calls also
hold the `mock-tools.json` lookup table.

| Folder | Benchmark | Definitions |
| --- | --- | --- |
| [`ck-synthetic-task/`](ck-synthetic-task/) | CK-Synthetic-Task ([runner](../ck-synthetic-task/README.md)) | `appointments`, `medicare` |
| [`ck-eq/`](ck-eq/) | CK-EQ ([benchmark](../ck-eq/README.md)) | `northfield-bank` (bank support), `riverside-medical` (clinic support), `brightline-sales` (outbound sales), `ava-assistant-inbound` (personal assistant) |
| [`ck-task/`](ck-task/README.md) | CK-Task ([benchmark](../ck-task/README.md)) | `northbridge-bank`, `riverside-health`: base prompts only |

The tool definitions and mock data are the contract used for scoring. You may serve them from your own tool endpoint or
configure equivalent provider-native mock tools; the externally observable tool names, input schemas and returned data
must match.

Do not combine two definitions in one agent run. For CK-Synthetic-Task, select the matching `suite` in the runner
configuration. The reference agent and the mock-tool server take the definition's name (`appointments`) or its grouped
path (`ck-synthetic-task/appointments`).
