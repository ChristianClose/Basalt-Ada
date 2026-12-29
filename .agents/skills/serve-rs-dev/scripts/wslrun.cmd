@echo off
rem usage (from the repo root): .agents\skills\serve-rs-dev\scripts\wslrun.cmd <script.sh>
rem Runs a bash script from this folder inside the archlinux WSL distro, stripping CRLF first.
wsl -d archlinux -- bash -c "tr -d '\r' < /mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/.agents/skills/serve-rs-dev/scripts/%1 | bash"
