#!/bin/sh
# Generate the API reference into docs/api (not committed). Needs: pip install "lasertensor[docs]"
set -e
# lasertensor.catalogue, .sweep, .laser.search and .laser.verify are pulled in by the package pages themselves.
pdoc lasertensor lasertensor.tensor lasertensor.families lasertensor.decomposition lasertensor.rates \
  lasertensor.laser lasertensor.laser.api lasertensor.laser.cw90 \
  lasertensor.laser.certificate lasertensor.laser.family lasertensor.laser.omega \
  lasertensor.cli lasertensor.errors lasertensor.bundled -o "${1:-docs/api}"
