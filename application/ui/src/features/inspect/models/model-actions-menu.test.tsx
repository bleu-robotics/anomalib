// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { toast } from '@anomalib-studio/toast';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { getMockedModelData } from 'mocks/mock-model';
import { HttpResponse } from 'msw';
import { SchemaJob } from 'src/api/openapi-spec';
import { http } from 'src/api/utils';
import { server } from 'src/msw-node-setup';

import { render } from '../../../../tests/utils';
import { ModelActionsMenu } from './model-actions-menu.component';

vi.mock('@anomalib-studio/toast', async () => {
    const actual = await vi.importActual('@anomalib-studio/toast');
    return { ...actual, toast: vi.fn() };
});

const mockedJob: SchemaJob = {
    id: 'job-1',
    project_id: '123',
    type: 'training',
    status: 'completed',
    progress: 100,
    payload: { model_name: 'patchcore' },
    message: 'Training completed successfully',
};

const openMenu = async (selectedModelId: string) => {
    const model = getMockedModelData({ id: 'model-1', job: mockedJob });
    render(<ModelActionsMenu model={model} selectedModelId={selectedModelId} />);

    await userEvent.click(await screen.findByRole('button', { name: 'model actions' }));
};

describe('ModelActionsMenu', () => {
    describe('unload', () => {
        beforeEach(() => {
            vi.clearAllMocks();
        });

        it('unloads an inactive model from memory', async () => {
            const unloadSpy = vi.fn();
            server.use(
                http.post('/api/projects/{project_id}/models/{model_id}:unload', ({ params }) => {
                    unloadSpy(params.model_id);
                    return new HttpResponse(null, { status: 204 });
                })
            );

            await openMenu('model-2');
            await userEvent.click(await screen.findByRole('menuitem', { name: 'Unload from memory' }));

            await waitFor(() => {
                expect(unloadSpy).toHaveBeenCalledExactlyOnceWith('model-1');
                expect(toast).toHaveBeenCalledWith(expect.objectContaining({ type: 'success' }));
            });
        });

        it('shows an error when the model cannot be unloaded', async () => {
            server.use(
                http.post('/api/projects/{project_id}/models/{model_id}:unload', () =>
                    // @ts-expect-error -- test intentionally returns error response
                    HttpResponse.json({ detail: 'in use' }, { status: 409 })
                )
            );

            await openMenu('model-2');
            await userEvent.click(await screen.findByRole('menuitem', { name: 'Unload from memory' }));

            await waitFor(() => {
                expect(toast).toHaveBeenCalledWith(expect.objectContaining({ type: 'error' }));
            });
        });

        it('is not available for the active model', async () => {
            await openMenu('model-1');

            expect(await screen.findByRole('menuitem', { name: 'Activate' })).toBeVisible();
            expect(screen.queryByRole('menuitem', { name: 'Unload from memory' })).not.toBeInTheDocument();
        });
    });
});
