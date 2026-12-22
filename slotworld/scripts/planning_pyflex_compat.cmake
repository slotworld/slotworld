# Pass with -DCMAKE_PROJECT_PyFleX_INCLUDE=... when configuring PyFleX: adds planning_pyflex_compat.cpp to the module.
set(PLANNING_FLEX_COMPAT "${CMAKE_CURRENT_LIST_DIR}/planning_pyflex_compat.cpp")
cmake_language(EVAL CODE "cmake_language(DEFER CALL target_sources pyflex PRIVATE \"${PLANNING_FLEX_COMPAT}\")")
