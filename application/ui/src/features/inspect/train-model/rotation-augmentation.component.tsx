// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { SchemaRotationAugmentation } from '@anomalib-studio/api/spec';
import { Checkbox, Flex, NumberField, Switch, Text } from '@geti-ui/ui';

export const DEFAULT_ROTATION: SchemaRotationAugmentation = { max_angle: 15, upside_down: false, copies: 8 };

interface RotationAugmentationProps {
    rotation: SchemaRotationAugmentation | null;
    onRotationChange: (rotation: SchemaRotationAugmentation | null) => void;
}

export const RotationAugmentation = ({ rotation, onRotationChange }: RotationAugmentationProps) => {
    return (
        <Flex direction='column' gap='size-100'>
            <Switch
                isEmphasized
                isSelected={rotation !== null}
                onChange={(isSelected) => onRotationChange(isSelected ? DEFAULT_ROTATION : null)}
            >
                Add rotated copies of the images
            </Switch>

            {rotation !== null && (
                <>
                    <Text>
                        Every training image gets {rotation.copies} rotated copies. Validation images get one, so that
                        the detection threshold also suits rotated parts. Test images are not changed.
                    </Text>
                    <Flex gap='size-300' alignItems='end'>
                        <NumberField
                            label='Maximum angle (±°)'
                            minValue={1}
                            maxValue={45}
                            step={1}
                            value={rotation.max_angle}
                            onChange={(max_angle) => {
                                if (!Number.isNaN(max_angle)) {
                                    onRotationChange({ ...rotation, max_angle });
                                }
                            }}
                        />
                        <Checkbox
                            isEmphasized
                            isSelected={rotation.upside_down}
                            onChange={(upside_down) => onRotationChange({ ...rotation, upside_down })}
                        >
                            Parts can also be rotated by 180°
                        </Checkbox>
                    </Flex>
                </>
            )}
        </Flex>
    );
};
