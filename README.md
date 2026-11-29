# bearing-fault

Detect and classify rolling-element bearing faults from vibration signals.

**Problem.** Bearings are one of the most common failure points in rotating machinery
(motors, pumps, fans, gearboxes). When a bearing fails without warning, a production line
stops — unplanned downtime, scrapped parts, and sometimes secondary damage to the shaft or
housing. A small crack on a race shows up in the vibration signal long before the machine
sounds wrong, so a maintenance team that can read that signal can schedule a bearing swap
during planned downtime instead of after a breakdown.

**Who it helps.** Plant maintenance engineers, reliability teams, and anyone running
condition-monitoring on rotating equipment.

**Approach.** Classical signal processing first (FFT, Hilbert envelope spectrum, kurtosis,
bearing defect frequencies), then machine learning on top of those features.

Dataset: [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter).

> Status: Day 1 — scaffolding in progress.

## License

MIT
