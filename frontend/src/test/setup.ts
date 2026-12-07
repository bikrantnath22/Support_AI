import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach } from 'vitest'

const OriginalRequest = globalThis.Request
globalThis.Request = class PatchedRequest extends OriginalRequest {
  constructor(input: RequestInfo | URL, init?: RequestInit) {
    const resolved =
      typeof input === 'string' && input.startsWith('/')
        ? `http://localhost${input}`
        : input
    super(resolved, init)
  }
}

afterEach(() => {
  cleanup()
})
