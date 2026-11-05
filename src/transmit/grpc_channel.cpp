#include "transmit/grpc_channel.hpp"

#include <grpcpp/grpcpp.h>

#include <algorithm>

namespace edge::transmit {

    std::shared_ptr<grpc::Channel> makeEdgeChannel(const std::string& server_address,
                                                   std::chrono::milliseconds reconnect_backoff_max) {
        grpc::ChannelArguments args;
        const int max_ms = static_cast<int>(reconnect_backoff_max.count());
        const int min_ms = std::min(200, max_ms);
        args.SetInt(GRPC_ARG_INITIAL_RECONNECT_BACKOFF_MS, min_ms);
        args.SetInt(GRPC_ARG_MIN_RECONNECT_BACKOFF_MS, min_ms);
        args.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, max_ms);
        return grpc::CreateCustomChannel(server_address, grpc::InsecureChannelCredentials(), args);
    }

}