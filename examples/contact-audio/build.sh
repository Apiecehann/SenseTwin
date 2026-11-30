#!/usr/bin/env bash
set -euo pipefail
# Requires the .NET 8 SDK. The source checkout is read-only after checkout.
git clone https://github.com/alters-mit/clatter.git assets/tools/clatter-source
git -C assets/tools/clatter-source checkout --detach 79cac6cbe3f7c452ba28b56c7da4a0124ad04806
dotnet publish tools/clatter/SeededImpact.csproj --configuration Release \
  --output assets/tools/clatter --self-contained false
