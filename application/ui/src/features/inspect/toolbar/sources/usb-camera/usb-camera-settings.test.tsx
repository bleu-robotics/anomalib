// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { TestProviders } from 'src/providers';

import { UsbCameraSourceConfig } from '../util';
import { UsbCameraSettings } from './usb-camera-settings.component';
import { usbCameraBodyFormatter } from './utils';

const getMockState = (props: Partial<UsbCameraSourceConfig> = {}): UsbCameraSourceConfig => ({
    id: 'test-id',
    name: 'Test Camera',
    device_id: 4,
    project_id: 'test-project',
    source_type: 'usb_camera' as const,
    ...props,
});

const AUTOMATIC = { width: null, height: null, exposure_ms: null, gain: null, white_balance: null };
const FIXED = { width: 1920, height: 1080, exposure_ms: 16.6, gain: 16, white_balance: 3000 };

describe('UsbCameraSettings', () => {
    const renderSettings = (state: UsbCameraSourceConfig) => {
        render(
            <TestProviders>
                <form aria-label='settings'>
                    <UsbCameraSettings defaultState={state} />
                </form>
            </TestProviders>
        );
    };

    const getBody = () =>
        usbCameraBodyFormatter(new FormData(screen.getByRole<HTMLFormElement>('form', { name: 'settings' })));

    it('sends automatic settings by default', () => {
        renderSettings(getMockState());

        expect(screen.queryByRole('textbox', { name: 'Exposure (ms)' })).not.toBeInTheDocument();
        expect(screen.queryByRole('textbox', { name: 'Temperature (K)' })).not.toBeInTheDocument();
        expect(getBody()).toMatchObject(AUTOMATIC);
    });

    it('sends the settings that were saved', () => {
        renderSettings(getMockState(FIXED));

        expect(getBody()).toMatchObject(FIXED);
    });

    it('keeps a saved resolution that is not in the list', () => {
        renderSettings(getMockState({ width: 960, height: 540 }));

        expect(getBody()).toMatchObject({ width: 960, height: 540 });
    });

    it('sends the resolution that is selected', async () => {
        renderSettings(getMockState());

        await userEvent.click(screen.getByRole('button', { name: /Resolution/ }));
        await userEvent.click(await screen.findByRole('option', { name: '1280 x 720' }));

        expect(getBody()).toMatchObject({ ...AUTOMATIC, width: 1280, height: 720 });
    });

    it('sends the values of fixed settings', async () => {
        renderSettings(getMockState());

        await userEvent.click(screen.getByRole('switch', { name: 'Fixed exposure' }));
        await userEvent.click(screen.getByRole('switch', { name: 'Fixed white balance' }));

        const exposure = screen.getByRole('textbox', { name: /Exposure/ });
        await userEvent.clear(exposure);
        await userEvent.type(exposure, '12.5');
        await userEvent.tab();

        expect(getBody()).toMatchObject({ ...AUTOMATIC, exposure_ms: 12.5, gain: 64, white_balance: 4600 });
    });

    it('clears saved values when settings become automatic again', async () => {
        renderSettings(getMockState(FIXED));

        await userEvent.click(screen.getByRole('switch', { name: 'Fixed exposure' }));
        await userEvent.click(screen.getByRole('switch', { name: 'Fixed white balance' }));

        expect(getBody()).toMatchObject({ ...AUTOMATIC, width: 1920, height: 1080 });
    });
});
