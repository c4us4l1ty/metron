import { Suspense } from "react";
import { VideoLab } from "@/components/video-lab";

export default function Page() {
  return (
    <Suspense fallback={null}>
      <VideoLab />
    </Suspense>
  );
}
