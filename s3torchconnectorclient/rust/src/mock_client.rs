/*
 * Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
 * // SPDX-License-Identifier: BSD
 */

use std::num::NonZeroU32;
use std::sync::Arc;

use mountpoint_s3_client::mock_client::{MockClient, MockClientConfig, MockObject};
use pyo3::{pyclass, pymethods};

use crate::MountpointS3Client;

#[derive(Clone)]
#[pyclass(
    name = "MockMountpointS3Client",
    module = "s3torchconnectorclient._mountpoint_s3_client",
    frozen,
    skip_from_py_object
)]
pub struct PyMockClient {
    mock_client: Arc<MockClient>,
    #[pyo3(get)]
    pub(crate) throughput_target_gbps: f64,
    #[pyo3(get)]
    pub(crate) region: String,
    #[pyo3(get)]
    pub(crate) part_size: usize,
    #[pyo3(get)]
    pub(crate) user_agent_prefix: String,
    #[pyo3(get)]
    pub(crate) unsigned: bool,
    #[pyo3(get)]
    pub(crate) force_path_style: bool,
    #[pyo3(get)]
    max_attempts: usize,
    #[pyo3(get)]
    pub(crate) requester_pays: bool,
    #[pyo3(get)]
    pub(crate) max_active_connections: Option<NonZeroU32>,
}

#[pymethods]
impl PyMockClient {
    #[new]
    #[pyo3(signature = (region, bucket, throughput_target_gbps = 10.0, part_size = 8 * 1024 * 1024, user_agent_prefix="mock_client".to_string(), unsigned=false, force_path_style=false, max_attempts=10, requester_pays=false, max_active_connections=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        region: String,
        bucket: String,
        throughput_target_gbps: f64,
        part_size: usize,
        user_agent_prefix: String,
        unsigned: bool,
        force_path_style: bool,
        max_attempts: usize,
        requester_pays: bool,
        max_active_connections: Option<NonZeroU32>,
    ) -> PyMockClient {
        let config = MockClientConfig::default().bucket(bucket).part_size(part_size);
        let mock_client = Arc::new(MockClient::new(config));

        PyMockClient {
            mock_client,
            region,
            throughput_target_gbps,
            part_size,
            user_agent_prefix,
            unsigned,
            force_path_style,
            max_attempts,
            requester_pays,
            max_active_connections,
        }
    }

    fn create_mocked_client(&self) -> MountpointS3Client {
        MountpointS3Client::new(
            self.region.clone(),
            self.user_agent_prefix.to_string(),
            self.throughput_target_gbps,
            self.part_size,
            None,
            self.unsigned,
            self.force_path_style,
            self.max_attempts,
            self.mock_client.clone(),
            None,
            self.requester_pays,
            self.max_active_connections,
        )
    }

    fn add_object(&self, key: String, data: Vec<u8>) {
        self.mock_client.add_object(&key, MockObject::from(data));
    }

    fn remove_object(&self, key: String) {
        self.mock_client.remove_object(&key);
    }
}
