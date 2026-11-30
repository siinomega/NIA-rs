
use std::sync::Arc;

use cudarc::driver::{
    sys,
    CudaGraph,
    CudaStream,
    DriverError,
};

#[derive(Debug)]
pub enum GraphCaptureError<E> {
    Driver(DriverError),
    Workload(E),
    Invalidated,
}

pub struct GraphExecutor {
    graph: CudaGraph,
}

impl GraphExecutor {
    pub fn capture<E>(stream: &Arc<CudaStream>, workload: impl FnOnce() -> Result<(), E>, ) -> Result<Self, GraphCaptureError<E>> {
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(GraphCaptureError::Driver)?;


        if let Err(error) = workload() {
            let _ = stream.end_capture(sys::CUgraphInstantiate_flags(0));

            return Err(GraphCaptureError::Workload(error));
        }

        let graph = stream
            .end_capture(sys::CUgraphInstantiate_flags(0))
            .map_err(GraphCaptureError::Driver)?
            .ok_or(GraphCaptureError::Invalidated)?;

        Ok(Self { graph })
    }

    pub fn launch(&self) -> Result<(), DriverError> {
        self.graph.launch()
    }
}
