ffxapi_src = [
  'ffxapi_d3d12.cpp',
]

ffxapi_dll = shared_library('amd_fidelityfx_dx12', ffxapi_src,
  name_prefix         : '',
  dependencies        : [ dxgi_dep, util_dep, winemetal_dep ],
  include_directories : [ mullion_include_path ],
  install             : true,
  install_dir         : windows_builtin_install_dir,
  vs_module_defs      : 'amd_fidelityfx_dx12.def',
)

if wine_builtin_dll
custom_target('postprocess_libffxapi',
  input : ffxapi_dll,
  output: 'amd_fidelityfx_dx12.dll.postproc',
  command : [ winebuild, '--builtin', '@INPUT@' ],
  depends : ffxapi_dll,
  build_by_default : true
)
endif
