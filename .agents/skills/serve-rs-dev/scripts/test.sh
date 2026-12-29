source <(tr -d '\r' < /mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/.agents/skills/serve-rs-dev/scripts/env.sh)
# Full serve-rs test run. Prints compile errors, the test summary, and ONLY the failures that are not in
# baseline_failures.txt (the 6 environment failures: root user, no CUDA driver, CRLF models.cmake).
# $TEST_FILTER is empty when run through wslrun.cmd, so everything runs.
S=/mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/.agents/skills/serve-rs-dev/scripts
cargo test --no-fail-fast -- $TEST_FILTER > ~/test.log 2>&1
grep -E '^(error(\[|:)|warning: unused)' ~/test.log | head -30
grep -B2 -A12 -E '^error(\[E[0-9]+\])?:' ~/test.log | head -80
grep -E '^test result' ~/test.log
sed -n '/^failures:$/,$p' ~/test.log | grep -E '^    [a-z_:0-9]+$' | sort -u > ~/failures.txt
echo "--- NEW failures vs baseline:"; comm -13 <(tr -d '\r' < $S/baseline_failures.txt | sort -u) ~/failures.txt
echo "--- end"
