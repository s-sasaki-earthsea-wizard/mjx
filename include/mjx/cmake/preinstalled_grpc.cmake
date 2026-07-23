set(protobuf_MODULE_COMPATIBLE TRUE)
find_package(Threads REQUIRED)
# Distro protobuf packages (e.g. Ubuntu 24.04) ship no CMake config file,
# so fall back to the FindProtobuf module, which also defines
# protobuf::libprotobuf since CMake 3.9.
find_package(Protobuf CONFIG)
if(NOT Protobuf_FOUND)
  find_package(Protobuf REQUIRED)
endif()
find_package(gRPC CONFIG REQUIRED)

message(STATUS "Using Protobuf ${Protobuf_VERSION}")
message(STATUS "Using gRPC ${gRPC_VERSION}")

set(_PROTOBUF_LIBPROTOBUF protobuf::libprotobuf)
find_program(_PROTOBUF_PROTOC protoc)
set(_GRPC_GRPCPP gRPC::grpc++)
set(_REFLECTION gRPC::grpc++_reflection)
find_program(_GRPC_CPP_PLUGIN_EXECUTABLE grpc_cpp_plugin)
