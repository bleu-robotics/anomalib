// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';

import { Flex, Item, NumberField, Picker, Switch, Text } from '@geti-ui/ui';

import { UsbCameraSourceConfig } from '../util';
import { DEFAULT_RESOLUTION, formatResolution } from './utils';

const RESOLUTIONS = ['640x480', '1280x720', '1920x1080'];

const DEFAULT_EXPOSURE_MS = 20;
const DEFAULT_GAIN = 64;
const DEFAULT_WHITE_BALANCE = 4600;

type UsbCameraSettingsProps = {
    defaultState: UsbCameraSourceConfig;
};

const getResolutionItems = (current: string) => {
    const resolutions = RESOLUTIONS.includes(current) ? RESOLUTIONS : [...RESOLUTIONS, current];

    return [
        { id: DEFAULT_RESOLUTION, name: 'Camera default' },
        ...resolutions
            .filter((resolution) => resolution !== DEFAULT_RESOLUTION)
            .map((resolution) => ({ id: resolution, name: resolution.replace('x', ' x ') })),
    ];
};

export const UsbCameraSettings = ({ defaultState }: UsbCameraSettingsProps) => {
    const [isExposureFixed, setIsExposureFixed] = useState(defaultState.exposure_ms != null);
    const [isWhiteBalanceFixed, setIsWhiteBalanceFixed] = useState(defaultState.white_balance != null);

    const resolution = formatResolution(defaultState);

    return (
        <Flex direction='column' gap='size-150'>
            <Picker
                width='100%'
                label='Resolution'
                name='resolution'
                items={getResolutionItems(resolution)}
                defaultSelectedKey={resolution}
            >
                {(item) => <Item key={item.id}>{item.name}</Item>}
            </Picker>

            <Switch isEmphasized isSelected={isExposureFixed} onChange={setIsExposureFixed}>
                Fixed exposure
            </Switch>
            {isExposureFixed && (
                <Flex gap='size-200'>
                    <NumberField
                        isRequired
                        flex='1'
                        label='Exposure (ms)'
                        name='exposure_ms'
                        minValue={0.1}
                        maxValue={1000}
                        step={0.1}
                        defaultValue={defaultState.exposure_ms ?? DEFAULT_EXPOSURE_MS}
                    />
                    <NumberField
                        isRequired
                        flex='1'
                        label='Gain'
                        name='gain'
                        minValue={0}
                        step={1}
                        defaultValue={defaultState.gain ?? DEFAULT_GAIN}
                    />
                </Flex>
            )}

            <Switch isEmphasized isSelected={isWhiteBalanceFixed} onChange={setIsWhiteBalanceFixed}>
                Fixed white balance
            </Switch>
            {isWhiteBalanceFixed && (
                <NumberField
                    isRequired
                    width='100%'
                    label='Temperature (K)'
                    name='white_balance'
                    minValue={1000}
                    maxValue={10000}
                    step={10}
                    formatOptions={{ useGrouping: false }}
                    defaultValue={defaultState.white_balance ?? DEFAULT_WHITE_BALANCE}
                />
            )}

            <Text>
                Use the same settings to capture the dataset and for inference. A multiple of 10 ms avoids flicker under
                50 Hz lighting. Exposures above 33 ms lower the frame rate.
            </Text>
        </Flex>
    );
};
