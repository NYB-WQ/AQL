Core Alignment with the Paper

Algorithm design: Chapter 3 (AQL algorithm, dynamic parameters, multi-objective reward)

Experimental setup: Section 4.1 (ARM Cortex-M3 platform, 12,500 lines of C code, dynamic workload scenarios)

Performance metrics: Section 4.3 (92% statement coverage, 63% CPU utilisation, <2% deadline miss rate)

Statistical validation: ANOVA (p < 0.01)

Environment Preparation
Hardware Constraint Emulation

The experimental platform in the paper is ARM Cortex-M3 (32 KB RAM + 128 KB Flash). This repository emulates the constraints via software limits:

# (Optional) Simulate a memory limit (32 KB) on Linux
ulimit -n 32768