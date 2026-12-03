# Test-only `toy` container format plugin proving the one-directory format contract.
target_sources(${VELRI_FORMAT_TARGET} PRIVATE
    "${VELRI_FORMAT_DIR}/toy.c"
)
