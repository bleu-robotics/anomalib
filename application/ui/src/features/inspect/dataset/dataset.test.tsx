// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { getMockedMediaItem } from 'mocks/mock-media-item';
import { HttpResponse } from 'msw';
import { http } from 'src/api/utils';
import { server } from 'src/msw-node-setup';

import { render } from '../../../../tests/utils';
import { StatusBarProvider } from '../footer/status-bar/status-bar-context';
import { downloadBlob } from '../utils';
import { Dataset } from './dataset.component';

// The grid is virtualized, which needs a layout that jsdom does not provide
vi.mock('src/components/virtualizer-grid-layout/virtualizer-grid-layout.component', () => ({
    VirtualizerGridLayout: () => null,
}));

vi.mock('../utils', async (importOriginal) => ({
    ...(await importOriginal<typeof import('../utils')>()),
    downloadBlob: vi.fn(),
}));

const mockImages = ({ normal, anomalous }: { normal: number; anomalous: number }) => {
    server.use(
        http.get('/api/projects/{project_id}/images', ({ request }) => {
            const total = new URL(request.url).searchParams.get('is_anomalous') === 'true' ? anomalous : normal;

            return HttpResponse.json({ media: [], pagination: { offset: 0, limit: 20, count: 0, total } });
        })
    );
};

const renderDataset = () =>
    render(
        <StatusBarProvider>
            <Dataset />
        </StatusBarProvider>
    );

describe('Dataset', () => {
    it('shows the number of images of each label', async () => {
        mockImages({ normal: 33, anomalous: 5 });

        renderDataset();

        const normalTab = await screen.findByRole('tab', { name: 'Normal' });
        const anomalousTab = screen.getByRole('tab', { name: 'Anomalous' });

        await waitFor(() => {
            expect(normalTab).toHaveTextContent('Normal (33)');
            expect(anomalousTab).toHaveTextContent('Anomalous (5)');
        });
    });

    it('explains what anomalous images are used for when there are none', async () => {
        mockImages({ normal: 33, anomalous: 0 });

        renderDataset();

        await userEvent.click(await screen.findByRole('tab', { name: 'Anomalous' }));

        expect(await screen.findByText('No anomalous images yet')).toBeVisible();
    });

    it.each([
        { tab: 'Normal', isAnomalous: 'false' },
        { tab: 'Anomalous', isAnomalous: 'true' },
    ])('uploads images with the label of the $tab tab', async ({ tab, isAnomalous }) => {
        const uploadSpy = vi.fn();
        mockImages({ normal: 1, anomalous: 0 });
        server.use(
            http.post('/api/projects/{project_id}/images', ({ request }) => {
                uploadSpy(new URL(request.url).searchParams.get('is_anomalous'));
                return HttpResponse.json(getMockedMediaItem({}), { status: 201 });
            })
        );

        const { container } = renderDataset();
        await userEvent.click(await screen.findByRole('tab', { name: tab }));
        await screen.findByRole('button', { name: `Upload ${tab.toLowerCase()} images` });

        const input = container.querySelector('input[type="file"]') as HTMLInputElement;
        fireEvent.change(input, { target: { files: [new File(['image'], 'image.png', { type: 'image/png' })] } });

        await waitFor(() => {
            expect(uploadSpy).toHaveBeenCalledExactlyOnceWith(isAnomalous);
        });
    });

    it('downloads the dataset as a zip file', async () => {
        mockImages({ normal: 3, anomalous: 1 });
        server.use(
            http.get('/api/projects/{project_id}', () =>
                HttpResponse.json({ id: 'project-id', name: 'Housing line 2' })
            ),
            http.get('/api/projects/{project_id}/images:export', () =>
                HttpResponse.arrayBuffer(new TextEncoder().encode('zip').buffer, {
                    headers: { 'Content-Type': 'application/zip' },
                })
            )
        );

        renderDataset();

        const button = await screen.findByRole('button', { name: 'Export dataset' });
        await waitFor(() => expect(button).toBeEnabled());
        await userEvent.click(button);

        await waitFor(() => {
            expect(downloadBlob).toHaveBeenCalledExactlyOnceWith(expect.any(Blob), 'housing_line_2_dataset.zip');
        });
    });

    it('cannot export an empty dataset', async () => {
        mockImages({ normal: 0, anomalous: 0 });

        renderDataset();

        const normalTab = await screen.findByRole('tab', { name: 'Normal' });
        await waitFor(() => expect(normalTab).toHaveTextContent('Normal (0)'));
        expect(screen.getByRole('button', { name: 'Export dataset' })).toBeDisabled();
    });
});
