# Worked example of a mutation check (see SKILL.md section 3): neuter CancelOnDrop::drop in handler_raw.rs,
# run the run_tests module, expect "dropping_the_future_cancels_the_run ... FAILED", then restore the file.
# Copy this file, change F/old/new/filter, and keep the unconditional restore line.
source <(tr -d '\r' < /mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/.agents/skills/serve-rs-dev/scripts/env.sh)
F=/mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/serve-rs/src/handler_raw.rs
cp $F /tmp/handler_raw.rs.fixed3
python3 - <<'EOF'
p='/mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/serve-rs/src/handler_raw.rs'
s=open(p,newline='').read()
old='            self.cancel.set();'
assert s.count(old)==1
open(p,'w',newline='').write(s.replace(old,'            let _ = &self.cancel;'))
print("mutated")
EOF
timeout 200 cargo test -- run_tests 2>&1 | grep -E '^test |test result' | cut -c1-200
cp /tmp/handler_raw.rs.fixed3 $F
echo restored
