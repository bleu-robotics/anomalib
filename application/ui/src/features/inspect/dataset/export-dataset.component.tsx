// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { $api, fetchClient } from '@anomalib-studio/api';
import { useProjectIdentifier } from '@anomalib-studio/hooks';
import { toast } from '@anomalib-studio/toast';
import { Button } from '@geti-ui/ui';
import { useMutation } from '@tanstack/react-query';

import { downloadBlob, sanitizeFilename } from '../utils';

interface ExportDatasetProps {
    isDisabled: boolean;
}

/** Downloads the normal and anomalous images of the project as a zip file. */
export const ExportDataset = ({ isDisabled }: ExportDatasetProps) => {
    const { projectId } = useProjectIdentifier();
    const { data: project } = $api.useQuery('get', '/api/projects/{project_id}', {
        params: { path: { project_id: projectId } },
    });

    const exportMutation = useMutation({
        mutationFn: async () => {
            const response = await fetchClient.GET('/api/projects/{project_id}/images:export', {
                params: { path: { project_id: projectId } },
                parseAs: 'blob',
            });

            if (response.error) {
                throw new Error('Export failed');
            }

            return response.data as Blob;
        },
        onSuccess: async (blob) => {
            await downloadBlob(blob, `${sanitizeFilename(project?.name ?? 'project')}_dataset.zip`);
        },
        onError: () => {
            toast({ type: 'error', message: 'The dataset could not be exported.' });
        },
    });

    return (
        <Button
            variant='secondary'
            isDisabled={isDisabled || exportMutation.isPending}
            isPending={exportMutation.isPending}
            onPress={() => exportMutation.mutate()}
        >
            Export dataset
        </Button>
    );
};
