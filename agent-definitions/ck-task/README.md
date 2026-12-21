# CK-Task agent prompts

The agent under test on the Real Calls board (CK-Task) is a phone assistant for one of two made-up companies:

- [`northbridge-bank/`](northbridge-bank/): Northbridge Bank, with car insurance (finance scenarios)
- [`riverside-health/`](riverside-health/): Riverside Health (healthcare scenarios)

Each folder holds the `system-prompt.txt` the models ran with, the `first-message.txt` greeting and the
`tool-definitions.json` they could call. Every model gets the same prompt for a scenario.

These are the base versions (the inbound call with no scenario-specific lines). The prompt's "Call details" block is
filled per call (date and time, inbound or outbound, who is called and why), and a few scenarios add a line or two.
The tool-definition files have small per-scenario variants.

Not published: the scenarios, the caller recordings, the per-scenario mock-tool data and the main-task checks. They
are the held-out test set; publishing them would let a model be tuned to the test.
