# Source this file before running a production stage in its Python environment.
# Use a separate shell for each stage. Never pick up a different installed QVC.
_qvc_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export QVC_DATA_DIR="${QVC_DATA_DIR:-$_qvc_root/data}"
export QVC_EIV_TAU_Z_FIXED=0
export QVC_CUT_SED_REDUCED_CHI2_MAX=5
export QVC_CUT_SED_CHI2_STATISTIC=stored
export JAX_ENABLE_X64=1
export PYTHONPATH="$_qvc_root/src:${JAXSEDFIT_SRC:-$_qvc_root/../jaxsedfit/src}${PYTHONPATH:+:$PYTHONPATH}"
unset _qvc_root
