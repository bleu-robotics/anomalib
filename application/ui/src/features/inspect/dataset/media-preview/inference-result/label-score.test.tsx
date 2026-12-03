// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from '@testing-library/react';

import { LabelScore } from './label-score.component';

describe('LabelScore', () => {
    it('shows the score of an inspected part', () => {
        render(<LabelScore label='Anomalous' score={0.83} />);
        expect(screen.getByText('83%')).toBeVisible();
    });

    it('shows no score for a part that was not inspected', () => {
        render(<LabelScore label='Not inspected' score={0} />);
        expect(screen.getByText('Not inspected')).toBeVisible();
        expect(screen.queryByText('0%')).not.toBeInTheDocument();
    });
});
