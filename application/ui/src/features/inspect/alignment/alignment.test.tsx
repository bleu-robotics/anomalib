// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { getMockedMediaItem } from 'mocks/mock-media-item';
import { HttpResponse } from 'msw';
import { useQueryState } from 'nuqs';
import type { SchemaAlignmentSettings } from 'src/api/openapi-spec';
import { http } from 'src/api/utils';
import { server } from 'src/msw-node-setup';

import { render } from '../../../../tests/utils';
import { Alignment } from './alignment.component';

vi.mock('nuqs', async () => ({ ...(await vi.importActual('nuqs')), useQueryState: vi.fn() }));

const SETTINGS: SchemaAlignmentSettings = {
    enabled: true,
    focal_length: null,
    focal_height: 480,
    min_score: 0.65,
    cad_filename: null,
    reference_media_id: null,
    guess: null,
};

const mockSettings = (settings: Partial<SchemaAlignmentSettings>) =>
    server.use(http.get('/api/projects/{project_id}/alignment', () => HttpResponse.json({ ...SETTINGS, ...settings })));

describe('Alignment', () => {
    beforeEach(() => {
        vi.mocked(useQueryState).mockReturnValue(['media-1', vi.fn()] as never);
    });

    it('says what is missing before images can be aligned', async () => {
        mockSettings({ cad_filename: 'part.stl' });

        render(<Alignment />);

        expect(await screen.findByText(/set the camera's focal length, choose a reference image/)).toBeVisible();
    });

    it('turns the alignment on and off', async () => {
        const patchSpy = vi.fn();
        mockSettings({ enabled: false });
        server.use(
            http.patch('/api/projects/{project_id}/alignment', async ({ request }) => {
                patchSpy(await request.json());
                return HttpResponse.json(SETTINGS);
            })
        );

        render(<Alignment />);
        await userEvent.click(await screen.findByRole('switch', { name: 'Align parts with their CAD' }));

        await waitFor(() => expect(patchSpy).toHaveBeenCalledWith({ enabled: true }));
    });

    it('uploads the CAD', async () => {
        const uploadSpy = vi.fn();
        mockSettings({});
        server.use(
            http.put('/api/projects/{project_id}/alignment/cad', async ({ request }) => {
                uploadSpy(((await request.formData()).get('file') as File).name);
                return HttpResponse.json({ ...SETTINGS, cad_filename: 'part.stl' });
            })
        );

        const { container } = render(<Alignment />);
        await screen.findByRole('button', { name: 'Upload CAD' });
        const input = container.querySelector('input[type="file"]') as HTMLInputElement;
        fireEvent.change(input, { target: { files: [new File(['solid'], 'part.stl')] } });

        await waitFor(() => expect(uploadSpy).toHaveBeenCalledWith('part.stl'));
    });

    it('takes the selected image as reference and shows the fitted CAD', async () => {
        const referenceSpy = vi.fn();
        mockSettings({ cad_filename: 'part.stl', focal_length: 616 });
        server.use(
            http.post('/api/projects/{project_id}/alignment:reference', async ({ request }) => {
                referenceSpy(await request.json());
                return HttpResponse.json({ status: 'aligned', score: 0.83, overlay: 'AAAA', aligned: 'AAAA' });
            })
        );

        render(<Alignment />);
        await userEvent.click(await screen.findByRole('button', { name: 'Use the selected image as reference' }));

        expect(await screen.findByText('Aligned, edge score 0.83')).toBeVisible();
        expect(referenceSpy).toHaveBeenCalledWith({ media_id: 'media-1' });
        expect(screen.getByRole('img', { name: 'The part with the fitted CAD' })).toBeVisible();
    });

    it('lets an image be picked in the panel', async () => {
        vi.mocked(useQueryState).mockReturnValue([null, vi.fn()] as never);
        const referenceSpy = vi.fn();
        mockSettings({ cad_filename: 'part.stl', focal_length: 616 });
        server.use(
            http.get('/api/projects/{project_id}/images', () =>
                HttpResponse.json({
                    media: [getMockedMediaItem({ id: 'media-7' })],
                    pagination: { offset: 0, limit: 50, count: 1, total: 1 },
                })
            ),
            http.post('/api/projects/{project_id}/alignment:reference', async ({ request }) => {
                referenceSpy(await request.json());
                return HttpResponse.json({ status: 'no_part' });
            })
        );

        render(<Alignment />);
        const reference = await screen.findByRole('button', { name: 'Use the selected image as reference' });
        expect(reference).toBeDisabled();
        await userEvent.click(await screen.findByRole('button', { name: 'Image 1' }));
        await userEvent.click(reference);

        await waitFor(() => expect(referenceSpy).toHaveBeenCalledWith({ media_id: 'media-7' }));
    });

    it('needs a reference before checking an image', async () => {
        mockSettings({ cad_filename: 'part.stl', focal_length: 616 });

        render(<Alignment />);

        expect(await screen.findByRole('button', { name: 'Check the selected image' })).toBeDisabled();
    });
});
