# EP64 URMA WRITE Dispatch

`SymmBuffer(..., dispatch_urma_write=True)` enables source-initiated writes for the Dispatch stage of low-latency MegaMoE. Create the owner collectively on all 64 ranks. Views created with `base=owner` inherit its Dispatch mode. Use `low_latency=True` and leave the POD Union mapping unset. Combine uses MTE by default. To use URMA for Combine as well, collectively call `owner.prepare_combine_urma(rank_hosts)` once and pass `combine_urma=True` on each forward. Use the same list of physical host IDs on every rank. In this mode, cross-host Combine uses URMA and same-host Combine uses MTE. The default buffer still uses the regular MTE Dispatch path.

## Run the balanced Flash case

Use eight Ascend 950 hosts with eight cards per host and the same installed build and CANN environment. The HCCL rank graph must provide a UBC_CTP link from each rank to every other rank for the URMA run. Activate the Python and CANN environments before starting the workers.

The test script starts eight local processes. Set `WORLD_SIZE=8` and set `RANK` to the node index from 0 to 7. Set the same reachable `MASTER_ADDR` and unused `MASTER_PORT` on all eight hosts. Use the correct HCCL data network for each host.

From the repository root, define the same workload on each host.

```bash
export WORLD_SIZE=8
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# Set RANK, MASTER_ADDR, MASTER_PORT and OUTPUT_DIR for this deployment.

flash=(--num-processes 8 --hidden 5120 --intermediate-hidden 2304
       --num-experts 384 --num-topk 6 --num-shared-experts 1
       --num-tokens 1024 --num-max-tokens-per-rank 1024
       --activation-clamp 10 --routing balanced --low-latency 1
       --out-dtype bfloat16 --clock-align 0
       --skip-baseline --num-correctness-tests 3)
```

Start each mode on all eight hosts and let it finish before switching modes. Keep each run in a fresh directory.

```bash
python tests/test_mega_moe.py "${flash[@]}" --combine-policy mte \
    --samples-dir "$OUTPUT_DIR/mte"
python tests/test_mega_moe.py "${flash[@]}" --dispatch-urma-write --combine-policy mte \
    --samples-dir "$OUTPUT_DIR/urma-dispatch" --dispatch-phase-dir "$OUTPUT_DIR/urma-dispatch-phase"
python tests/test_mega_moe.py "${flash[@]}" --dispatch-urma-write --combine-policy urma \
    --samples-dir "$OUTPUT_DIR/urma-both" --dispatch-phase-dir "$OUTPUT_DIR/urma-both-phase"
```

The fixture generates inputs and weights with fixed seeds. The balanced routing sends 16 rows from each source rank to each expert, so every local expert receives 1024 rows. On each rank, the URMA run also executes fused MTE using the same activations, weights and routes. It checks the BF16 output bit for bit and checks expert counts for both input seeds. `--skip-baseline` skips the external DeepEP reference. The fused MTE checks still run. The explicit URMA Combine run also prints the total number of rows sent by URMA Combine.

Each mode uses 10 warmups and 30 uninstrumented measurements with the benchmark's cold L2 configuration. The logged kernel time is the largest per-rank mean across 64 ranks. Per-launch CSV files are written under `case001_bs1024_shared1/rankNNNN_msprof.csv` within the selected samples directory.

`--dispatch-phase-dir` saves a separate instrumented URMA launch as `case001_bs1024_shared1/rankNNNN_dispatch_phase.npy`. These files contain the rank-local int64 phase records. They use a different format from the existing MegaMoE timer. Keep `--timer-dir` and `--profile-timer` for runs using the regular path. The URMA phase capture is optional and does not enter the performance measurements.
