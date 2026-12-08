@echo off
setlocal
cd /d "%~dp0"
if not exist "node_modules" (
  echo [ED-KVM Dashboard] Installing dependencies...
  call npm install
)
echo [ED-KVM Dashboard] Starting web cockpit and opening default browser...
call npm run start
