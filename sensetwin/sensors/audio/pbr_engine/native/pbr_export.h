// Native entry point visibility.
#ifndef PBR_ABI
# if defined(_WIN32)
#  ifdef __cplusplus
#   define PBR_ABI extern "C" __declspec(dllexport)
#  else
#   define PBR_ABI __declspec(dllexport)
#  endif
# else
#  ifdef __cplusplus
#   define PBR_ABI extern "C" __attribute__((visibility("default")))
#  else
#   define PBR_ABI __attribute__((visibility("default")))
#  endif
# endif
#endif
