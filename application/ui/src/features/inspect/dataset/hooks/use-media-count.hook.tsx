// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { $api } from '@anomalib-studio/api';
import { useProjectIdentifier } from '@anomalib-studio/hooks';

export const getMediaCountOptions = (projectId: string, isAnomalous: boolean) =>
    $api.queryOptions('get', '/api/projects/{project_id}/images', {
        params: { path: { project_id: projectId }, query: { limit: 1, offset: 0, is_anomalous: isAnomalous } },
    });

/** Number of normal or anomalous images in the dataset, undefined while loading. */
export const useMediaCount = (isAnomalous: boolean) => {
    const { projectId } = useProjectIdentifier();
    const { data } = $api.useQuery('get', '/api/projects/{project_id}/images', {
        params: { path: { project_id: projectId }, query: { limit: 1, offset: 0, is_anomalous: isAnomalous } },
    });

    return data?.pagination.total;
};
