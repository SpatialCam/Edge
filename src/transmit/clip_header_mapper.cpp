#include "transmit/clip_header_mapper.hpp"

#include "edge_event.pb.h"   // 빌드 디렉터리(generated)

#include <algorithm>
#include <cstddef>

namespace edge::transmit {

    namespace pb = edge::event::v1;

    namespace {
        pb::SegmentEnd toPbSegmentEnd(clip::SegmentEnd e) {
            switch (e) {
            case clip::SegmentEnd::Continues:   return pb::SEGMENT_END_CONTINUES;
            case clip::SegmentEnd::RunEnd:      return pb::SEGMENT_END_RUN_END;
            case clip::SegmentEnd::Interrupted: return pb::SEGMENT_END_INTERRUPTED;
            case clip::SegmentEnd::None:        break;
            }
            return pb::SEGMENT_END_UNSPECIFIED;
        }

        // 빈 값·skip 과 같은 값·앞에 나온 것과 중복을 빼고 싣는다
        template <typename Add>
        void addUnique(const std::vector<std::string>& ids, const std::string& skip, Add add) {
            for (std::size_t i = 0; i < ids.size(); ++i) {
                const auto& id = ids[i];
                const auto seen_end = ids.begin() + static_cast<std::ptrdiff_t>(i);
                if (id.empty() || id == skip || std::find(ids.begin(), seen_end, id) != seen_end) continue;
                add(id);
            }
        }
    }

    std::string encodeClipHeader(const clip::ClipMeta& m) {
        pb::ClipHeader h;
        const bool segment = m.isSegment();
        h.set_event_id(m.event_id);
        h.set_camera_id(m.camera_id);
        h.set_start_wall_ms(m.start_wall_ms);
        h.set_end_wall_ms(m.end_wall_ms);
        h.set_event_wall_ms(segment ? m.start_wall_ms : m.event_wall_ms);
        h.set_content_type(m.content_type);
        h.set_width(m.width);
        h.set_height(m.height);
        h.set_fps(m.fps);
        h.set_truncated(m.truncated);
        if (segment) {
            // 조각: 대표 이미지·병합 이벤트가 없다(계약). 14–18 만 더 싣는다.
            h.set_recording_run_id(m.recording_run_id);
            h.set_segment_index(m.segment_index);
            h.set_segment_end(toPbSegmentEnd(m.segment_end));
            addUnique(m.episode_ids, std::string(), [&](const std::string& id) { h.add_episode_ids(id); });
            h.set_segment_init_size(m.segment_init_size);
        } else {
            h.set_keyframe_jpeg(m.keyframe_jpeg);
            addUnique(m.extra_event_ids, m.event_id, [&](const std::string& id) { h.add_extra_event_ids(id); });
        }
        // total_bytes 는 sendOnce 가 실제 payload 로 채운다
        std::string out;
        h.SerializeToString(&out);
        return out;
    }

}
