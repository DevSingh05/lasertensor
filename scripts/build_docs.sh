#!/bin/sh
# Generate the API reference into docs/api (not committed). Needs: pip install "lasertensor[docs]"
set -e
pdoc lasertensor lasertensor.tensor lasertensor.families lasertensor.decomposition lasertensor.rates \
  lasertensor.laser lasertensor.laser.api lasertensor.laser.cw90 lasertensor.laser.verify \
  lasertensor.laser.search lasertensor.laser.certificate lasertensor.laser.family lasertensor.laser.omega \
  lasertensor.catalogue lasertensor.sweep lasertensor.cli lasertensor.errors lasertensor.bundled -o docs/api
